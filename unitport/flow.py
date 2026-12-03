# -*- coding: utf-8 -*-
"""Training Flow on this machine: the helper's built-in orchestrator (training_flow_design.md §5.1, H1-H6).

A canvas with several Trainers is a Training Flow: one run per Trainer, in dependency order, the Output's run last.
A downstream run reads an upstream run's trained policy as its frozen lower policy (``port: "policy"``) or starts
from its checkpoint (``port: "start"``); the cloud compile emits every child with that checkpoint left empty, and
the orchestrator fills it at dispatch. On UnitPort Host that orchestrator is the relay's PipelineHub
(``workers/relay/src/pipeline_hub.ts``, the reference semantics). For the ``helper`` and ``docker`` targets it is
this module, so a flow keeps running with the page closed:

* the page sends the relay's start payload once (``start-flow``); the person at this terminal allows the whole flow
  once; the authoritative state lives on disk under ``<workspace>/training/flows/<flow_id>/`` (atomic writes) and is
  re-read when the daemon restarts;
* each child runs through the ordinary single-run machinery (``bundle.precheck`` -> ``bundle.materialize`` ->
  ``Runner.start`` / ``Runner.start_remote``), so its run dir, ``results.json`` and ``policy_results.json`` are the
  ones ``sync-runs`` already lists and a reopened page back-registers (H5);
* the gate, the fill and the refusals are Python twins of the relay's pure functions (``validate_flow_start``,
  ``judge_gate``, ``apply_upstream``), held to the same answers by ``protocol/training_flow/cases.json``;
* the fill reads LOCAL files: the upstream run's newest ``model_<N>.pt`` (re-hashed at dispatch against the sha
  recorded at its gate), its exported bundle's ``deploy_meta.json`` and ``manifest.json``. The pins it writes name
  that file as ``local: helper://<abs>`` (``policies.LOCAL_FIELD``), and a start point becomes a ``helper://`` seed
  -- never a page-chosen path, which ``bundle.refuse_local_sources`` refuses;
* a reused upstream (trained earlier, unchanged) is pinned before anything starts: the page signs its checkpoint,
  ``deploy_meta.json`` and ``manifest.json``; the checkpoint is downloaded into ``<workspace>/training/runs/_flow/
  <flow_id>/`` (run scratch, ``lanes.TRANSIENT_DIRS``) and must hash to the page's sha256 or the start is refused.

The status object is the relay's ``unitport.pipeline_status@1`` (``status_of``), so the page reads one shape; every
change is emitted as a ``flow-status`` event and ``sync-runs`` lists the flows for a page that opens later.
"""

from __future__ import annotations

import copy
import json
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import config as _config

PIPELINE_STATUS_SCHEMA = "unitport.pipeline_status@1"

PIPELINE_ID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
PROJECT_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}")
BUNDLE_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
DIGEST_RE = re.compile(r"[0-9a-f]{64}")
KEY_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
MODEL_RE = re.compile(r"model_(\d+)\.pt")
RUN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")

MAX_CHILDREN = 17
MAX_TOTAL_BYTES = 48 * 1024 * 1024
MAX_CKPT_BYTES = 512 * 1024 * 1024
MAX_JSON_BYTES = 8 * 1024 * 1024
#: How often a worker re-reads its current run when nothing woke it (a finished run wakes it at once).
POLL_S = 5.0
#: How long one renewal of a child's download links may wait for the relay's answer.
RENEW_TIMEOUT_S = 60.0

TERMINAL = frozenset({"done", "stopped", "failed"})

#: The relay's ACTIONS table, verbatim.
ACTIONS: Dict[str, List[str]] = {
    "gate_failed": ["continue", "retrain", "stop"],
    "run_failed": ["retrain", "stop"],
    "no_iterations": ["retrain", "stop"],
    "teacher_layout_drift": ["retrain", "stop"],
    "teacher_missing": ["retrain", "stop"],
    "insufficient_credit": ["continue", "stop"],
    "project_busy": ["continue", "stop"],
    "bundle_unreadable": ["continue", "retrain", "stop"],
    "upstream_layout_drift": ["retrain", "stop"],
    "upstream_missing": ["retrain", "stop"],
}


# ---------------------------------------------------------------------------
# JavaScript value semantics, so the twins answer exactly what the relay answers
# ---------------------------------------------------------------------------
class _Undefined:
    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "undefined"


_UNDEF: Any = _Undefined()


def _get(o: Any, k: str) -> Any:
    return o.get(k, _UNDEF) if isinstance(o, dict) else _UNDEF


def _nullish(v: Any) -> bool:
    return v is None or v is _UNDEF


def _js_str(v: Any) -> str:
    """``String(v)``."""
    if v is _UNDEF:
        return "undefined"
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, str):
        return v
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(int(v)) if v.is_integer() else repr(v)
    if isinstance(v, list):
        return ",".join("" if _nullish(x) else _js_str(x) for x in v)
    return "[object Object]"


def _str0(v: Any) -> str:
    """``String(v ?? "")``."""
    return "" if _nullish(v) else _js_str(v)


def _truthy(v: Any) -> bool:
    if v is None or v is _UNDEF or v is False:
        return False
    if isinstance(v, bool):
        return True
    if isinstance(v, (int, float)):
        return v == v and v != 0
    if isinstance(v, str):
        return v != ""
    return True


def _is_obj(v: Any) -> bool:
    """``typeof v === "object" && v !== null``."""
    return isinstance(v, (dict, list))


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _eq(a: Any, b: Any) -> bool:
    """``a === b`` for JSON values (objects compare by identity, as in JS)."""
    if a is _UNDEF or b is _UNDEF:
        return a is b
    if a is None or b is None:
        return a is b
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b
    if _is_num(a) and _is_num(b):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    return a is b


def _refuse(status: int, error: str, message: str) -> Dict[str, Any]:
    return {"ok": False, "status": status, "error": error, "message": message}


# ---------------------------------------------------------------------------
# Pure twins of pipeline_hub.ts
# ---------------------------------------------------------------------------
def teacher_entries(bundle: Any) -> Optional[List[Any]]:
    """``bundle.spec.launch.needs.teacher_checkpoints``."""
    refs = _get(_get(_get(_get(bundle, "spec"), "launch"), "needs"), "teacher_checkpoints")
    return refs if isinstance(refs, list) else None


def frozen_entries(bundle: Any) -> Optional[List[Any]]:
    """``bundle.spec.launch.needs.frozen_policies``."""
    refs = _get(_get(_get(_get(bundle, "spec"), "launch"), "needs"), "frozen_policies")
    return refs if isinstance(refs, list) else None


def resume_of(bundle: Any) -> Optional[Dict[str, Any]]:
    """``bundle.spec.launch.resume`` when it is an object."""
    r = _get(_get(_get(bundle, "spec"), "launch"), "resume")
    return r if isinstance(r, dict) else None


def check_run_needs(raw: Any, vocab: Tuple[str, ...]) -> Dict[str, Any]:
    """``checkRunNeeds`` against ``vocab`` (on this machine: what the target lane fills)."""
    raw_needs = raw if isinstance(raw, list) else []
    needs = [n for n in raw_needs if isinstance(n, str) and n in vocab]
    unknown = [n for n in raw_needs if not isinstance(n, str) or n not in vocab]
    if unknown:
        return {"error": "this deployment does not know how to satisfy: %s. Reload the page."
                         % ", ".join(_js_str(n) for n in unknown)}
    return {"needs": needs}


def check_teachers(children: List[Dict[str, Any]], at: int, expert_keys: Dict[str, int]) -> Optional[Dict[str, Any]]:
    """``checkTeachers``: the teacher pins of the distill child at ``at`` against the experts of its own run."""
    distill = children[at]
    if "teacher_checkpoints" not in distill["needs"]:
        return _refuse(400, "invalid_request", "the distill child must ask for teacher_checkpoints")
    entries = teacher_entries(distill["bundle"])
    if not entries:
        return _refuse(400, "invalid_request", "the distill bundle pins no teacher checkpoints")
    named: Dict[str, int] = {}
    for e in entries:
        if not _truthy(e) or not _is_obj(e):
            return _refuse(400, "invalid_request", "a teacher pin is not an object")
        expert = _get(e, "expert")
        if not _nullish(expert):
            k = _js_str(expert)
            i = expert_keys.get(k)
            if i is None:
                return _refuse(422, "pipeline_child_mismatch",
                               "the distill bundle names expert %s, which no child trains" % k)
            if not _eq(_get(e, "expert_doc_digest"), children[i]["doc_digest"]):
                return _refuse(422, "pipeline_child_mismatch",
                               "the distill bundle was compiled against a different document for expert %s; "
                               "compile the pipeline again" % k)
            if not _eq(_get(e, "key"), k):
                return _refuse(400, "invalid_request", "the teacher pin for expert %s carries another key" % k)
            ld = _get(e, "layout_digest")
            if not isinstance(ld, str) or not ld:
                return _refuse(400, "invalid_request", "the teacher pin for expert %s carries no layout digest" % k)
            named[k] = named.get(k, 0) + 1
        else:
            obj, sha = _get(e, "object"), _get(e, "sha256")
            if (not isinstance(obj, str) or not obj or not isinstance(sha, str)
                    or DIGEST_RE.fullmatch(sha) is None):
                return _refuse(400, "invalid_request",
                               "the Library teacher %s carries no object and checksum" % _js_str(_get(e, "key")))
    for k in expert_keys:
        if named.get(k) != 1:
            return _refuse(422, "pipeline_child_mismatch", "expert %s must be named by exactly one teacher pin" % k)
    return None


def _base_child(c: Dict[str, Any], where: str, bundle_ids: set, vocab: Tuple[str, ...]) -> Dict[str, Any]:
    items = _get(c, "items")
    if (not isinstance(items, list) or not items
            or any(not isinstance(x, str) or not x for x in items)):
        return _refuse(400, "invalid_request", "%s: items must be a non-empty list of Task item ids" % where)
    digest = _str0(_get(c, "doc_digest"))
    if DIGEST_RE.fullmatch(digest) is None:
        return _refuse(400, "invalid_request", "%s: doc_digest must be 64 hex characters" % where)
    bundle_id = _str0(_get(c, "bundle_id"))
    if BUNDLE_ID_RE.fullmatch(bundle_id) is None:
        return _refuse(400, "invalid_request", "%s: invalid bundle_id" % where)
    if bundle_id in bundle_ids:
        return _refuse(400, "invalid_request",
                       "%s: two children would export into the same bundle %s" % (where, bundle_id))
    bundle_ids.add(bundle_id)
    if not isinstance(_get(c, "bundle"), dict):
        return _refuse(400, "invalid_request", "%s: bundle is required" % where)
    needs = check_run_needs(_get(c, "needs"), vocab)
    if "error" in needs:
        return _refuse(400, "invalid_request", "%s: %s" % (where, needs["error"]))
    return {"items": items, "digest": digest, "bundle_id": bundle_id, "needs": needs["needs"]}


#: The relay's run-need vocabulary (unitport_run.ts RUN_NEED_VOCAB); the parity cases are judged against it.
RUN_NEED_VOCAB = ("config", "log_dir", "motions", "robot_usd", "checkpoint_storage", "teacher_checkpoints",
                  "frozen_policies")


def _validate_pipeline(body: Dict[str, Any], pipeline_id: str, project: str, doc_digest: str,
                       vocab: Tuple[str, ...]) -> Dict[str, Any]:
    """The non-flow branch of ``validatePipelineStart``: a Composite / Distill pipeline, experts then one distill."""
    raw = _get(body, "children")
    if not isinstance(raw, list) or len(raw) < 2 or len(raw) > MAX_CHILDREN:
        return _refuse(400, "invalid_request", "a pipeline has between 2 and %d children" % MAX_CHILDREN)
    children: List[Dict[str, Any]] = []
    bundle_ids: set = set()
    expert_keys: Dict[str, int] = {}
    for i, c in enumerate(raw):
        where = "child %d" % i
        if not _truthy(c) or not _is_obj(c):
            return _refuse(400, "invalid_request", "%s is not an object" % where)
        if isinstance(c, list):
            c = {}
        kind = _get(c, "kind")
        if not isinstance(kind, str) or kind not in ("expert", "distill"):
            return _refuse(400, "invalid_request", "%s: kind must be expert or distill" % where)
        key = _str0(_get(c, "key")) if kind == "expert" else None
        if kind == "expert" and KEY_RE.fullmatch(key or "") is None:
            return _refuse(400, "invalid_request", "%s: invalid teacher key" % where)
        if kind == "distill" and not _nullish(_get(c, "key")):
            return _refuse(400, "invalid_request", "%s: the distill child has no key" % where)
        if kind == "distill" and i != len(raw) - 1:
            return _refuse(400, "invalid_request", "the distill child must be the last child")
        if kind == "expert" and i == len(raw) - 1:
            return _refuse(400, "invalid_request", "the last child must be the distill child")
        base = _base_child(c, where, bundle_ids, vocab)
        if "ok" in base:
            return base
        if kind == "expert":
            if key in expert_keys:
                return _refuse(400, "invalid_request", "%s: teacher key %s is used twice" % (where, key))
            expert_keys[key] = i
        children.append({"kind": kind, "key": key, "run": None, "feeds": [], "reuse": None,
                         "items": base["items"], "doc_digest": base["digest"], "bundle": c["bundle"],
                         "bundle_id": base["bundle_id"], "needs": base["needs"]})
    if not expert_keys:
        return _refuse(400, "invalid_request", "a pipeline needs at least one expert child")
    bad = check_teachers(children, len(children) - 1, expert_keys)
    if bad:
        return bad
    return {"ok": True, "children": children, "pipeline_id": pipeline_id, "project": project,
            "doc_digest": doc_digest, "flow": None}


def validate_flow_start(body: Any, vocab: Tuple[str, ...] = RUN_NEED_VOCAB) -> Dict[str, Any]:
    """``validatePipelineStart``: a Training Flow (``flow`` present, ``validateFlowStart``) or a plain Composite /
    Distill pipeline. ``{ok: True, children, pipeline_id, project, doc_digest, flow}`` or ``{ok: False, status,
    error, message}``."""
    if not isinstance(body, dict):
        return _refuse(400, "invalid_request", "the request has no body")
    pipeline_id = _str0(_get(body, "pipeline_id"))
    if PIPELINE_ID_RE.fullmatch(pipeline_id) is None:
        return _refuse(400, "invalid_request", "pipeline_id must be a uuid")
    project = _str0(_get(body, "project"))
    if PROJECT_RE.fullmatch(project) is None:
        return _refuse(400, "invalid_request", "project is required")
    doc_digest = _str0(_get(body, "doc_digest"))
    if DIGEST_RE.fullmatch(doc_digest) is None:
        return _refuse(400, "invalid_request", "doc_digest must be 64 hex characters")
    flow = _get(body, "flow")
    if _nullish(flow):
        return _validate_pipeline(body, pipeline_id, project, doc_digest, vocab)
    output = _str0(_get(flow, "output"))
    if RUN_RE.fullmatch(output) is None:
        return _refuse(400, "invalid_request", "flow.output must name the Output's run")
    raw = _get(body, "children")
    if not isinstance(raw, list) or len(raw) < 2 or len(raw) > MAX_CHILDREN:
        return _refuse(400, "invalid_request", "a training flow has between 2 and %d children" % MAX_CHILDREN)
    children: List[Dict[str, Any]] = []
    bundle_ids: set = set()
    final_at: Dict[str, int] = {}
    seen_runs: set = set()
    open_run: Optional[Dict[str, Any]] = None
    for i, c in enumerate(raw):
        where = "child %d" % i
        if not _truthy(c) or not _is_obj(c):
            return _refuse(400, "invalid_request", "%s is not an object" % where)
        if isinstance(c, list):
            c = {}
        kind = _get(c, "kind")
        if not isinstance(kind, str) or kind not in ("train", "expert", "distill"):
            return _refuse(400, "invalid_request", "%s: kind must be train, expert or distill" % where)
        run = _str0(_get(c, "run"))
        if RUN_RE.fullmatch(run) is None:
            return _refuse(400, "invalid_request", "%s: run must name a Trainer's run" % where)
        if open_run is not None and open_run["run"] != run:
            return _refuse(400, "invalid_request", "%s: run %s has no distill child" % (where, open_run["run"]))
        if open_run is None and run in seen_runs:
            return _refuse(400, "invalid_request", "%s: the children of run %s are not together" % (where, run))
        seen_runs.add(run)
        base = _base_child(c, where, bundle_ids, vocab)
        if "ok" in base:
            return base
        key = _str0(_get(c, "key")) if kind == "expert" else None
        if kind == "expert" and KEY_RE.fullmatch(key or "") is None:
            return _refuse(400, "invalid_request", "%s: invalid teacher key" % where)
        if kind != "expert" and not _nullish(_get(c, "key")):
            return _refuse(400, "invalid_request", "%s: only an expert child has a key" % where)
        final = kind != "expert"
        raw_feeds = _get(c, "feeds")
        if _nullish(raw_feeds):
            raw_feeds = []
        if not isinstance(raw_feeds, list) or (not final and len(raw_feeds)):
            return _refuse(400, "invalid_request",
                           "%s: feeds must be a list, and only a run's last child has them" % where)
        feeds: List[Dict[str, str]] = []
        for f in raw_feeds:
            fr = _str0(_get(f, "run"))
            port = _get(f, "port")
            if fr not in final_at or not (_eq(port, "policy") or _eq(port, "start")):
                return _refuse(422, "pipeline_child_mismatch",
                               "%s: it reads run %s, which no earlier child trains" % (where, fr or "?"))
            if any(x["run"] == fr and x["port"] == port for x in feeds):
                return _refuse(400, "invalid_request", "%s: it reads the %s of run %s twice" % (where, port, fr))
            feeds.append({"run": fr, "port": port})
        reuse = None
        r = _get(c, "reuse")
        if not _nullish(r):
            if (not _truthy(r) or not _is_obj(r) or MODEL_RE.fullmatch(_str0(_get(r, "file"))) is None
                    or DIGEST_RE.fullmatch(_str0(_get(r, "sha256"))) is None):
                return _refuse(400, "invalid_request", "%s: reuse must name a model_<N>.pt and its sha256" % where)
            if i == len(raw) - 1:
                return _refuse(400, "invalid_request", "the Output's run is the one this flow trains")
            reuse = {"file": _js_str(r["file"]), "sha256": _js_str(r["sha256"])}
        children.append({"kind": kind, "key": key, "run": run, "feeds": feeds, "reuse": reuse,
                         "items": base["items"], "doc_digest": base["digest"], "bundle": c["bundle"],
                         "bundle_id": base["bundle_id"], "needs": base["needs"]})
        if kind == "expert":
            if open_run is None:
                open_run = {"run": run, "experts": {}}
            if key in open_run["experts"]:
                return _refuse(400, "invalid_request", "%s: teacher key %s is used twice" % (where, key))
            open_run["experts"][key] = i
            continue
        if kind == "distill":
            experts = open_run["experts"] if open_run is not None else {}
            bad = check_teachers(children, i, experts)
            if bad:
                return bad
            if not experts:
                return _refuse(400, "invalid_request", "%s: a distill run needs its experts first" % where)
            if reuse and experts and any(not children[at]["reuse"] for at in experts.values()):
                return _refuse(400, "invalid_request", "%s: a reused distill run reuses its experts too" % where)
        elif open_run is not None:
            return _refuse(400, "invalid_request", "%s: run %s has no distill child" % (where, open_run["run"]))
        open_run = None
        pins = frozen_entries(c["bundle"]) or []
        for e in pins:
            if not _truthy(e) or not _is_obj(e) or _nullish(_get(e, "upstream")):
                continue
            up = _js_str(e["upstream"])
            if not any(f["run"] == up and f["port"] == "policy" for f in feeds):
                return _refuse(422, "pipeline_child_mismatch",
                               "%s: its lower policy is trained by run %s, which it does not read" % (where, up))
            if not _eq(_get(e, "upstream_doc_digest"), children[final_at[up]]["doc_digest"]):
                return _refuse(422, "pipeline_child_mismatch",
                               "%s: it was compiled against a different document of run %s; compile the flow "
                               "again" % (where, up))
            ld = _get(e, "layout_digest")
            if not isinstance(ld, str) or not ld:
                return _refuse(400, "invalid_request",
                               "%s: the lower policy pin of run %s carries no layout digest" % (where, up))
            if "frozen_policies" not in base["needs"]:
                return _refuse(400, "invalid_request", "%s: a lower policy pin needs frozen_policies" % where)
        for f in [x for x in feeds if x["port"] == "policy"]:
            if len([e for e in pins if _truthy(e) and _eq(_get(e, "upstream"), f["run"])]) != 1:
                return _refuse(422, "pipeline_child_mismatch",
                               "%s: run %s's policy must be pinned exactly once" % (where, f["run"]))
        resume = resume_of(c["bundle"])
        starts = [x for x in feeds if x["port"] == "start"]
        if len(starts) > 1:
            return _refuse(400, "invalid_request", "%s: a run starts from one checkpoint" % where)
        rup = _get(resume, "upstream")
        if starts or not _nullish(rup):
            if not starts or not _eq(rup, starts[0]["run"]):
                return _refuse(422, "pipeline_child_mismatch",
                               "%s: its start point and the run it reads disagree" % where)
            if not _eq(_get(resume, "upstream_doc_digest"), children[final_at[starts[0]["run"]]]["doc_digest"]):
                return _refuse(422, "pipeline_child_mismatch",
                               "%s: it starts from a different document of run %s; compile the flow again"
                               % (where, starts[0]["run"]))
            if "checkpoint_storage" not in base["needs"]:
                return _refuse(400, "invalid_request", "%s: a start point needs checkpoint_storage" % where)
        final_at[run] = i
    if open_run is not None:
        return _refuse(400, "invalid_request", "run %s has no distill child" % open_run["run"])
    if children[-1]["run"] != output:
        return _refuse(400, "invalid_request", "the last child must be the Output's run")
    return {"ok": True, "children": children, "pipeline_id": pipeline_id, "project": project,
            "doc_digest": doc_digest, "flow": {"output": output}}


def apply_upstream(bundle: Dict[str, Any], child: Dict[str, Any], flow_id: str,
                   sources: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """``applyUpstream``, pure: a new bundle whose lower-policy pins, frozen-policy record, start point and
    ``deploy_meta.flow`` (C7) name the upstream checkpoints in ``sources``."""
    out = copy.deepcopy(bundle)
    meta = out.get("deploy_meta")
    if not (_truthy(meta) and _is_obj(meta)):
        meta = out["deploy_meta"] = {}
    fp = _get(meta, "frozen_policies")
    record = _get(fp, "policies") if _is_obj(fp) else _UNDEF
    if _nullish(record):
        record = {}
    pins = frozen_entries(out) or []
    resume = resume_of(out)
    upstream: List[Dict[str, Any]] = []
    seen: set = set()
    for f in (_get(child, "feeds") if not _nullish(_get(child, "feeds")) else []):
        src = sources.get(f["run"]) if isinstance(sources, dict) else None
        if not _truthy(src):
            return {"ok": False, "run": f["run"], "reason": "upstream_missing",
                    "detail": "Trainer %s has no checkpoint from this flow" % f["run"],
                    "criterion": None, "value": None, "threshold": None}
        ckpt = src["checkpoint"]
        if f["port"] == "policy":
            dm = _get(src, "deploy_meta")
            man = _get(src, "manifest")
            contract = _get(man, "deploy_contract")
            if _nullish(contract):
                contract = None
            digest = _get(_get(dm, "obs_layout"), "digest")
            for e in [x for x in pins if _truthy(x) and _eq(_get(x, "upstream"), f["run"])]:
                obs = _get(contract, "observations")
                if not _truthy(dm):
                    drift = "Trainer %s's bundle has no deploy record" % f["run"]
                elif not _eq(digest, _get(e, "layout_digest")):
                    drift = "Trainer %s's observation layout is not the one this run was compiled against" % f["run"]
                elif not _eq(_get(dm, "run_digest"), _get(e, "upstream_doc_digest")):
                    drift = "Trainer %s's bundle was trained from another version of its settings" % f["run"]
                elif not _truthy(contract) or not _truthy(obs) or not isinstance(obs, dict):
                    drift = "Trainer %s's bundle records no deploy observation rows" % f["run"]
                else:
                    drift = None
                if drift:
                    ld = _get(e, "layout_digest")
                    return {"ok": False, "run": f["run"], "reason": "upstream_layout_drift", "detail": drift,
                            "criterion": "obs_layout.digest", "value": digest if isinstance(digest, str) else None,
                            "threshold": None if _nullish(ld) else ld}
                e.update({"object": ckpt["object"], "file": ckpt["file"], "sha256": ckpt["sha256"],
                          "bytes": ckpt["bytes"]})
                row = record.get(_js_str(_get(e, "key"))) if isinstance(record, dict) else None
                if _truthy(row) and _is_obj(row) and isinstance(row, dict):
                    robot = _get(man, "robot")
                    if _nullish(robot):
                        robot = {}
                    sensors = _get(contract, "sensors")
                    joints = _get(robot, "joint_names")
                    row.update({"file": ckpt["file"], "sha256": ckpt["sha256"], "bundle": src["bundle_id"],
                                "upstream_contract": {
                                    "observations": obs,
                                    "sensors": sensors if isinstance(sensors, list) else [],
                                    "joint_names": joints if isinstance(joints, list) else [],
                                }})
        elif resume is not None and _eq(_get(resume, "upstream"), f["run"]):
            resume.update({"object": ckpt["object"], "name": ckpt["file"], "sha256": ckpt["sha256"],
                           "bytes": ckpt["bytes"]})
        if f["run"] not in seen:
            seen.add(f["run"])
            upstream.append({"run": f["run"], "bundle": src["bundle_id"], "sha256": ckpt["sha256"]})
    meta["flow"] = {"flow_id": flow_id, "run": _get(child, "run") if not _nullish(_get(child, "run")) else None,
                    "upstream": upstream}
    return {"ok": True, "bundle": out}


def row_belongs(row: str, items: List[str]) -> bool:
    """Whether a per_item row belongs to a child's items (gait channels are ``<item>__<gait>``)."""
    return any(row == it or row.startswith(it + "__") for it in items)


def latest_checkpoint(files: List[str]) -> Optional[Dict[str, Any]]:
    """The latest ``model_<N>.pt`` among file names, or None."""
    best = None
    for f in files:
        m = MODEL_RE.fullmatch(f)
        if m and (best is None or int(m.group(1)) > best["iteration"]):
            best = {"file": f, "iteration": int(m.group(1))}
    return best


def judge_gate(child: Dict[str, Any], report: Any, ckpt: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """``judgeGate``: exported, checkpoint_iteration >= 1, no per_item row of the child's items with verdict
    'failed'. Unavailable rows, or none at all, give 'unjudged', which passes and is recorded."""
    items = child["items"]
    report_path = "resource/bundles/%s/eval_report.json" % child["bundle_id"]
    has_report = _truthy(report)
    rid = _get(report, "run_id")
    ours = report if has_report and (not isinstance(rid, str) or not rid or rid == child.get("run_id")) else None
    cit = _get(ours, "checkpoint_iteration")
    iteration = cit if ours is not None and _is_num(cit) else (ckpt["iteration"] if ckpt else 0)
    per = _get(ours, "per_item")
    rows = ([r for r in per if row_belongs(_str0(_get(r, "item")), items)]
            if ours is not None and isinstance(per, list) else [])
    per_item = [{
        "item": _js_str(_get(r, "item")),
        "verdict": _js_str("unavailable" if _nullish(_get(r, "verdict")) else _get(r, "verdict")),
        "criteria_passed": _get(r, "criteria_passed") if _is_num(_get(r, "criteria_passed")) else None,
        "criteria_total": _get(r, "criteria_total") if _is_num(_get(r, "criteria_total")) else None,
    } for r in rows]
    any_failed = any(r["verdict"] == "failed" for r in per_item)
    all_passed = bool(per_item) and all(r["verdict"] == "passed" for r in per_item)
    verdict = "failed" if any_failed else "passed" if all_passed else "unjudged"
    if not has_report:
        reason = "this run's bundle carries no evaluation report"
    elif ours is None:
        reason = "the evaluation report in this bundle was written by another run"
    elif not per_item:
        reason = "the evaluation report judges none of this expert's items"
    elif verdict == "unjudged":
        reason = "some of this expert's criteria could not be measured"
    else:
        reason = None
    gate = {"verdict": verdict, "checkpoint_iteration": iteration, "report": report_path if has_report else None,
            "per_item": per_item, "reason": None if any_failed else reason, "continued": False}
    failed = None
    pc = _get(ours, "per_criterion")
    if any_failed and ours is not None and isinstance(pc, list):
        row = next((r for r in pc if row_belongs(_str0(_get(r, "item")), items) and _get(r, "passed") is False), None)
        if row is not None:
            v = _get(row, "value")
            th = _get(row, "threshold")
            failed = {"criterion": "%s: %s" % (_js_str(_get(row, "item")), _js_str(_get(row, "metric"))),
                      "value": v if (_is_num(v) or isinstance(v, str)) else None,
                      "threshold": None if _nullish(th) else th}
        else:
            failed = {"criterion": None, "value": None, "threshold": None}
    elif any_failed:
        failed = {"criterion": None, "value": None, "threshold": None}
    return {"gate": gate, "failed": failed, "no_iterations": not ckpt or iteration < 1}


def status_of(rec: Dict[str, Any]) -> Dict[str, Any]:
    """The public status object (``statusOf``). Internal fields never leave."""
    def child(c: Dict[str, Any]) -> Dict[str, Any]:
        end, exp = c.get("end"), c.get("export")
        return {
            "kind": c["kind"], "key": c.get("key"), "run": c.get("run"), "feeds": c.get("feeds") or [],
            "reused": bool(c.get("reused")), "items": c["items"], "doc_digest": c["doc_digest"],
            "bundle_id": c["bundle_id"], "state": c["state"], "attempt": c["attempt"], "run_id": c.get("run_id"),
            "session_id": c.get("session_id"), "queue_id": c.get("queue_id"), "started_at": c.get("started_at"),
            "ended_at": c.get("ended_at"), "gate": c.get("gate"), "checkpoint": c.get("checkpoint"),
            "end": {"status": end["status"], "error": end.get("error")} if end else None,
            "export": {"ok": exp["ok"], "code": exp["code"], "detail": exp.get("detail")} if exp else None,
        }
    return {
        "schema": PIPELINE_STATUS_SCHEMA, "pipeline_id": rec["pipeline_id"], "project": rec["project"],
        "doc_digest": rec["doc_digest"], "state": rec["state"], "current": rec.get("current"), "seq": rec["seq"],
        "updated_at": rec["updated_at"], "created_at": rec["created_at"],
        "children": [child(c) for c in rec["children"]], "pause": rec.get("pause"), "flow": rec.get("flow"),
    }


# ---------------------------------------------------------------------------
# Local files
# ---------------------------------------------------------------------------
HELPER = "helper://"


def _path_of(obj: str) -> Path:
    return Path(obj[len(HELPER):] if obj.startswith(HELPER) else obj)


def _hash(path: Path) -> Optional[Dict[str, Any]]:
    """sha256 + size of a local checkpoint, None when it is gone or over the limit."""
    from .robot_usd import _digest

    try:
        if not path.is_file() or path.stat().st_size > MAX_CKPT_BYTES:
            return None
        sha, size = _digest(path)
    except OSError:
        return None
    return {"sha256": sha, "bytes": size}


def _read_json(path: Optional[Path]) -> Optional[Dict[str, Any]]:
    """A JSON object file, None when it is missing, unreadable or not an object."""
    if path is None:
        return None
    try:
        if not path.is_file() or path.stat().st_size > MAX_JSON_BYTES:
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _write_json(path: Path, data: Any) -> None:
    """Atomic: a crash mid-write leaves the previous state, never half of one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".%s.tmp" % secrets.token_hex(4))
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def _now() -> str:
    return _config.now_iso()


def mint_run_id() -> str:
    return "run-%d-%s" % (int(time.time() * 1000), secrets.token_hex(5))


def workspace(cfg: Dict[str, Any]) -> Path:
    return Path((cfg.get("workspace", {}) or {}).get("dir") or (_config.config_dir() / "workspace")).expanduser()


def flows_root(cfg: Dict[str, Any]) -> Path:
    return workspace(cfg) / "training" / "flows"


def scratch_root(cfg: Dict[str, Any], flow_id: str) -> Path:
    """Reused checkpoints: inside the run tree (``startpoint`` containment) under a TRANSIENT_DIRS name, so no
    checkpoint scanner ever reads one as a run's output."""
    return workspace(cfg) / "training" / "runs" / "_flow" / flow_id


def signed_refs(bundle: Any) -> List[Dict[str, Any]]:
    """Every download link the page signed into a child's ``spec``: ``[{path, object}]``. The links expire (1-2 h)
    and a downstream child is dispatched hours later, so the orchestrator renews each one from its ``object`` (the
    path in the owner's storage the compile wrote beside it) right before dispatch. A link with no object could
    never be renewed; it is refused at start, naming where it sits."""
    out: List[Dict[str, Any]] = []

    def walk(node: Any, path: List[Any]) -> None:
        if isinstance(node, dict):
            url = node.get("url")
            if isinstance(url, str) and url:
                obj = node.get("object")
                if not isinstance(obj, str) or not obj or obj.startswith(HELPER) or "://" in obj:
                    raise FlowError(400, "invalid_request",
                                    "%s carries a download link but names no object in your storage, so this "
                                    "machine could not renew it later" % "/".join(str(x) for x in path))
                out.append({"path": list(path), "object": obj})
            for k, v in node.items():
                walk(v, path + [k])
        elif isinstance(node, list):
            for n, v in enumerate(node):
                walk(v, path + [n])

    if isinstance(bundle, dict):
        walk(bundle.get("spec"), ["spec"])
    return out


def _at(root: Any, path: List[Any]) -> Any:
    node = root
    for k in path:
        if isinstance(node, dict) and isinstance(k, str) and k in node:
            node = node[k]
        elif isinstance(node, list) and isinstance(k, int) and 0 <= k < len(node):
            node = node[k]
        else:
            return None
    return node


class FlowError(Exception):
    """A refusal shaped like the relay's HTTP answer."""

    def __init__(self, status: int, error: str, message: str):
        super().__init__(message)
        self.status, self.error, self.message = status, error, message


# ---------------------------------------------------------------------------
# One flow
# ---------------------------------------------------------------------------
class Flow:
    """One Training Flow: its record (``rec``, persisted), its children's bundles (on disk), its worker."""

    def __init__(self, mgr: "FlowManager", rec: Dict[str, Any]):
        self.mgr = mgr
        self.rec = rec
        self.lock = threading.RLock()
        self.wake_ev = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self._last_status = ""
        self._reattach_tried: set = set()
        self._waits: set = set()

    # --- persistence ---------------------------------------------------------
    @property
    def dir(self) -> Path:
        return flows_root(self.mgr.ctx.cfg) / self.rec["pipeline_id"]

    def bundle(self, i: int) -> Optional[Dict[str, Any]]:
        return _read_json(self.dir / "bundles" / ("%d.json" % i))

    def save(self) -> None:
        """Persist the record; the public status gets a new ``seq`` and is emitted only when it changed."""
        rec = self.rec
        now = json.dumps(status_of({**rec, "seq": 0, "updated_at": ""}), sort_keys=True)
        if now != self._last_status:
            rec["seq"] = int(rec.get("seq") or 0) + 1
            rec["updated_at"] = _now()
        _write_json(self.dir / "state.json", rec)
        if now != self._last_status:
            self._last_status = now
            self.mgr.emit_status(self)

    def status(self) -> Dict[str, Any]:
        return status_of(self.rec)

    def terminal(self) -> bool:
        return self.rec["state"] in TERMINAL

    def owns(self, run_id: str) -> bool:
        return any(c.get("run_id") == run_id for c in self.rec["children"])

    def wake(self) -> None:
        self.wake_ev.set()

    # --- the worker ----------------------------------------------------------
    def start_worker(self) -> None:
        if not self.mgr.threads or (self.thread is not None and self.thread.is_alive()):
            return
        self.thread = threading.Thread(target=self._work, name="unitport-flow-" + self.rec["pipeline_id"][:8],
                                       daemon=True)
        self.thread.start()

    def _work(self) -> None:
        while True:
            try:
                progressed = self.pump_once()
            except Exception as exc:  # noqa: BLE001 - a step that threw is retried, never fatal to the daemon
                self.mgr.note("[helper] training flow %s: step failed, retried: %s" % (
                    self.rec["pipeline_id"][:8], exc))
                progressed = False
            if self.terminal():
                return
            if not progressed:
                self.wake_ev.wait(POLL_S)
                self.wake_ev.clear()

    def pump_once(self) -> bool:
        """One step of the machine; a launch it decided on runs here, outside the lock. True when it launched."""
        with self.lock:
            if self.terminal():
                return False
            job = self.advance()
        if job is None:
            return False
        return self.launch(*job)

    # --- the machine (pipeline_hub.ts PipelineHub, on local files) ------------
    def _next_index(self, frm: int) -> Optional[int]:
        ch = self.rec["children"]
        for i in range(frm + 1, len(ch)):
            if ch[i]["state"] != "passed":
                return i
        return None

    def _pause(self, i: int, reason: str, detail: str, criterion: Any = None, value: Any = None,
               threshold: Any = None, actions: Optional[List[str]] = None) -> None:
        self.rec["state"] = "paused"
        self.rec["pause"] = {"child": i, "key": self.rec["children"][i].get("key"), "reason": reason,
                             "detail": detail, "criterion": criterion, "value": value, "threshold": threshold,
                             "actions": list(actions if actions is not None else ACTIONS[reason])}

    def advance(self) -> Optional[Tuple[int, str, Dict[str, Any]]]:
        """Move the flow as far as the facts allow; returns a launch ``(child, run_id, bundle)`` when a child is to
        be dispatched (the caller launches it outside the lock)."""
        rec = self.rec
        job = None
        for _guard in range(len(rec["children"]) * 3 + 3):
            if rec["state"] in TERMINAL or rec["state"] == "paused" or rec.get("current") is None:
                break
            i = rec["current"]
            c = rec["children"][i]
            if c["state"] == "passed":
                rec["current"] = self._next_index(i)
                if rec["current"] is None:
                    # Every child passed but the last child (the Output's run) ends as `done`.
                    rec["state"] = "failed"
                continue
            if c["state"] == "pending" and c.get("reuse"):
                if not self.use_reused(i):
                    break
                rec["current"] = self._next_index(i)
                continue
            if c["state"] == "pending":
                job = self.prepare(i)
                break
            if c["state"] in ("queued", "running"):
                if c["state"] == "queued" and c.get("_launching"):
                    break
                if not self.reconcile(i):
                    break
                continue
            break
        if rec["state"] in ("running", "queued"):
            cur = rec.get("current")
            rec["state"] = "queued" if cur is not None and rec["children"][cur]["state"] == "queued" else "running"
        self.save()
        return job

    def prepare(self, i: int) -> Optional[Tuple[int, str, Dict[str, Any]]]:
        """Fill child i's bundle (teachers, upstream) and mark it launching; None when a fill paused the flow."""
        c = self.rec["children"][i]
        bundle = self.bundle(i)
        if bundle is None:
            self.rec["state"] = "failed"
            self.rec["pause"] = None
            return None
        if c["kind"] == "distill":
            bundle = self.fill_teachers(i, bundle)
            if bundle is None:
                return None
        if self.rec.get("flow"):
            bundle = self.fill_upstream(i, bundle)
            if bundle is None:
                return None
        run_id = mint_run_id()
        bundle["run_id"] = run_id
        c.update({"state": "queued", "run_id": run_id, "started_at": _now(), "ended_at": None, "_launching": True,
                  "end": None, "export": None, "gate": None, "checkpoint": None})
        return i, run_id, bundle

    def renew(self, i: int, bundle: Dict[str, Any]) -> Tuple[str, Optional[str]]:
        """Fresh signed links for every page-signed object child i reads (outside the lock): ``("ok", None)``,
        ``("wait", why)`` while this machine is not connected to UnitPort, ``("refused", detail)`` otherwise."""
        refs = self.rec["children"][i].get("_signed") or []
        if not refs:
            return "ok", None
        objects = sorted({r["object"] for r in refs})
        try:
            res = self.mgr.ctx.request(_protocol().Verb.SIGN_INPUTS,
                                       {"pipeline_id": self.rec["pipeline_id"], "objects": objects},
                                       timeout=RENEW_TIMEOUT_S)
        except LinkDown as exc:
            return "wait", str(exc) or exc.__class__.__name__
        pay = (res or {}).get("payload") if isinstance(res, dict) else None
        if not isinstance(res, dict) or res.get("ok") is False or not isinstance(pay, dict):
            err = (pay or {}).get("error") if isinstance(pay, dict) else None
            why = (err or {}).get("message") if isinstance(err, dict) else None
            return "refused", "UnitPort did not renew the download links of this run: %s" % (why or "no answer")
        urls = pay.get("urls") if isinstance(pay.get("urls"), dict) else {}
        refused = pay.get("refused") if isinstance(pay.get("refused"), dict) else {}
        for o in objects:
            if not _is_http(urls.get(o)):
                return "refused", "the download link for %s could not be renewed: %s" % (
                    o, refused.get(o) or "no link was returned")
        for r in refs:
            node = _at(bundle, r["path"])
            if not isinstance(node, dict) or node.get("object") != r["object"]:
                return "refused", "the download link for %s could not be renewed: %s no longer names it" % (
                    r["object"], "/".join(str(x) for x in r["path"]))
            node["url"] = urls[r["object"]]
        return "ok", None

    def launch(self, i: int, run_id: str, bundle: Dict[str, Any]) -> bool:
        """Renew the child's links, then materialize and start it through the single-run machinery (outside the
        lock). True when it started; a dead link never reaches a dispatch."""
        state, why = self.renew(i, bundle)
        if state != "ok":
            with self.lock:
                c = self.rec["children"][i]
                if c.get("run_id") != run_id or self.terminal():
                    return False
                c.pop("_launching", None)
                c.update({"state": "pending", "run_id": None, "started_at": None})
                if state == "wait":
                    if run_id not in self._waits:
                        self._waits.add(run_id)
                        self.mgr.note("[helper] training flow %s waits for the link to UnitPort to renew the "
                                      "download links of its next run: %s" % (self.rec["pipeline_id"][:8], why))
                else:
                    self._pause(i, "bundle_unreadable", why or "")
                if self.rec["state"] == "queued":
                    self.rec["state"] = "running"
                self.save()
            return False
        ok, message, run_dir = True, "", None
        try:
            run_dir = self.mgr.launcher(bundle, self.rec.get("_target"))
        except Exception as exc:  # noqa: BLE001 - every refusal pauses the flow with its own words
            ok, message = False, str(exc) or exc.__class__.__name__
        with self.lock:
            c = self.rec["children"][i]
            if c.get("run_id") != run_id or self.terminal():
                # Stopped while it was starting: the run must not outlive its flow.
                if ok:
                    self.mgr.stop_run(run_id)
                return
            c.pop("_launching", None)
            if ok:
                c["state"] = "running"
                c["_run_dir"] = str(run_dir)
                self.rec["retry_count"] = 0
            else:
                c.update({"state": "pending", "run_id": None, "started_at": None})
                self._pause(i, "run_failed", message)
            if self.rec["state"] == "queued":
                self.rec["state"] = "running"
            self.save()
        return ok

    def _run_dir(self, c: Dict[str, Any]) -> Path:
        from .bundle import run_root

        return Path(c["_run_dir"]) if c.get("_run_dir") else run_root(self.mgr.ctx.cfg, "isaac_lab", c["run_id"])

    def reconcile(self, i: int) -> bool:
        """Read child i's run from its run dir and settle it if it is over. True when it changed for good."""
        rec = self.rec
        c = rec["children"][i]
        if not c.get("run_id"):
            return False
        if self.mgr.tracking(c["run_id"]):
            # Still this daemon's: its process, or `_finish` exporting the policy after the trainer exited.
            c["state"] = "running"
            return False
        run_dir = self._run_dir(c)
        rj = _read_json(run_dir / "run.json") or {}
        status = str(rj.get("status") or "")
        if status not in ("completed", "failed"):
            if status == "running" and rj.get("remote") and c["run_id"] not in self._reattach_tried:
                # A detached remote run outlives the helper: re-adopt it before calling it stale (as sync-runs does).
                self._reattach_tried.add(c["run_id"])
                if self.mgr.reattach(c["run_id"], rj, run_dir):
                    c["state"] = "running"
                    return False
            c.update({"state": "failed", "ended_at": c.get("ended_at") or _now(),
                      "end": {"status": "stale", "error": "the helper stopped while this run was training",
                              "stop_reason": None}})
            self._pause(i, "run_failed", "the helper stopped while this run was training, and the run is no "
                                         "longer attached to it; train it again", criterion="run", value="stale")
            return True
        rc = rj.get("returncode")
        c["end"] = {"status": status, "error": None if status == "completed" else "exit status %s" % rc,
                    "stop_reason": None}
        c["ended_at"] = c.get("ended_at") or rj.get("finished_at") or _now()
        c["export"] = self._export(run_dir)
        if status != "completed":
            c["state"] = "failed"
            from . import results

            if rc == 0 and results.latest_checkpoint(run_dir) is None:
                c["export"] = {"ok": False, "code": "no_checkpoint", "detail": "this run produced no trained "
                               "checkpoint", "files": []}
                self._pause(i, "no_iterations", "this run produced no trained checkpoint",
                            criterion="export", value="no_checkpoint")
            else:
                self._pause(i, "run_failed", "the run ended: %s" % c["end"]["error"], criterion="run", value=status)
            return True
        exp = c["export"]
        if not exp["ok"]:
            c["state"] = "failed"
            self._pause(i, "run_failed", exp.get("detail") or "no deploy bundle (%s)" % exp["code"],
                        criterion="export", value=exp["code"])
            return True
        if i == len(rec["children"]) - 1:
            c["state"] = "done"
            rec["state"] = "done"
            rec["current"] = None
            return True
        return self.gate(i)

    @staticmethod
    def _export(run_dir: Path) -> Dict[str, Any]:
        """The export verdict of a finished run: its persisted policy bundle (``policy_results.json``), or the
        reason the finalizer recorded."""
        pol = _read_json(run_dir / "policy_results.json")
        if pol and pol.get("bundle_dir"):
            names = [str(f.get("name")) for f in (pol.get("files") or []) if isinstance(f, dict) and f.get("name")]
            return {"ok": True, "code": "ok", "detail": None, "files": names, "bundle_dir": str(pol["bundle_dir"])}
        detail = None
        try:
            for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8", errors="replace").splitlines():
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if isinstance(ev, dict) and ev.get("kind") == "export" and ev.get("ok") is False:
                    detail = str(ev.get("error") or ev.get("line") or "")[:500] or None
        except OSError:
            pass
        return {"ok": False, "code": "export_failed", "detail": detail, "files": []}

    def gate(self, i: int) -> bool:
        """Judge an upstream run on its own export; record the checkpoint the next run reads."""
        from . import results

        c = self.rec["children"][i]
        run_dir = self._run_dir(c)
        bundle_dir = Path(c["export"]["bundle_dir"])
        found = results.latest_checkpoint(run_dir)
        m = MODEL_RE.fullmatch(found.name) if found is not None else None
        ckpt = {"file": found.name, "iteration": int(m.group(1))} if m else None
        report = _read_json(bundle_dir / "eval_report.json")
        judged = judge_gate(c, report, ckpt)
        c["gate"] = judged["gate"]
        if judged["no_iterations"] or not ckpt:
            c["state"] = "failed"
            self._pause(i, "no_iterations", "this expert produced no trained checkpoint",
                        criterion="checkpoint_iteration", value=judged["gate"]["checkpoint_iteration"],
                        threshold={"op": ">=", "v": 1})
            return True
        meta = _read_json(bundle_dir / "deploy_meta.json")
        hashed = _hash(found)
        if not hashed:
            c["state"] = "failed"
            self._pause(i, "teacher_missing", "%s could not be read from this expert's bundle" % ckpt["file"])
            return True
        layout = _get(_get(meta, "obs_layout"), "digest")
        c["checkpoint"] = {"object": HELPER + found.resolve().as_posix(), "file": ckpt["file"],
                           "sha256": hashed["sha256"], "bytes": hashed["bytes"],
                           "layout_digest": layout if isinstance(layout, str) else None}
        c["_meta_dir"] = str(bundle_dir)
        if judged["gate"]["verdict"] == "failed":
            c["state"] = "failed"
            f = judged["failed"]
            self._pause(i, "gate_failed", "the evaluation failed %s" % (f["criterion"] or "this expert's criteria"),
                        criterion=f["criterion"], value=f["value"], threshold=f["threshold"])
            return True
        c["state"] = "passed"
        self.rec["current"] = self._next_index(i)
        return True

    def use_reused(self, i: int) -> bool:
        """A reused run's checkpoint, pinned at start: still the bytes the page chose? Pauses when not."""
        c = self.rec["children"][i]
        ck = c.get("checkpoint") or {}
        now = _hash(_path_of(str(ck.get("object") or ""))) if ck else None
        if not now or now["sha256"] != (c.get("reuse") or {}).get("sha256"):
            self._pause(i, "upstream_missing", "the trained checkpoint %s of Trainer %s was replaced or removed; "
                                               "train it again" % ((c.get("reuse") or {}).get("file"), c.get("run")))
            return False
        c.update({"state": "passed", "reused": True, "gate": None})
        return True

    def _run_final(self, run: str) -> int:
        ch = self.rec["children"]
        for k in range(len(ch) - 1, -1, -1):
            if ch[k].get("run") == run and ch[k]["kind"] != "expert":
                return k
        return -1

    def fill_teachers(self, i: int, bundle: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """``fillTeachers`` on local files: the distillation's teacher pins from this flow's own expert runs."""
        out = copy.deepcopy(bundle)
        meta = out.get("deploy_meta") if isinstance(out.get("deploy_meta"), dict) else None
        teachers = _get(_get(meta, "distill"), "teachers")
        teachers = teachers if isinstance(teachers, dict) else {}
        ch = self.rec["children"]
        for e in teacher_entries(out) or []:
            if not isinstance(e, dict) or e.get("expert") is None:
                continue
            k = str(e["expert"])
            at = next((n for n, x in enumerate(ch) if x["kind"] == "expert" and x.get("key") == k
                       and x.get("run") == ch[i].get("run")), -1)
            c = ch[at] if at >= 0 else None
            if not c or c["state"] != "passed" or not c.get("checkpoint"):
                self._pause(max(at, 0), "teacher_missing", "expert %s has no checkpoint from this pipeline" % k)
                return None
            dm = _read_json(Path(c["_meta_dir"]) / "deploy_meta.json") if c.get("_meta_dir") else None
            digest = _get(_get(dm, "obs_layout"), "digest")
            if not dm or not _eq(digest, e.get("layout_digest", _UNDEF)):
                self._pause(at, "teacher_layout_drift",
                            ("expert %s's observation layout is not the one the distillation was compiled against" % k)
                            if dm else ("expert %s's bundle has no deploy record" % k),
                            criterion="obs_layout.digest", value=digest if isinstance(digest, str) else None,
                            threshold=e.get("layout_digest"))
                return None
            ck = c["checkpoint"]
            now = _hash(_path_of(ck["object"]))
            if not now or now["sha256"] != ck["sha256"]:
                self._pause(at, "teacher_missing",
                            "expert %s's checkpoint %s was replaced or removed since it was judged" % (k, ck["file"]))
                return None
            from .policies import LOCAL_FIELD

            e.update({"resource": c["bundle_id"], "file": ck["file"], "object": ck["object"],
                      "sha256": ck["sha256"], "bytes": ck["bytes"], LOCAL_FIELD: ck["object"]})
            row = teachers.get(k)
            if isinstance(row, dict):
                row.update({"resource": c["bundle_id"], "file": ck["file"], "sha256": ck["sha256"]})
        return out

    def fill_upstream(self, i: int, bundle: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """``fillUpstream`` on local files, then the helper's own last step: every upstream pin names its file as a
        ``local`` source and a start point becomes a ``helper://`` seed."""
        from .policies import LOCAL_FIELD

        c = self.rec["children"][i]
        ch = self.rec["children"]
        sources: Dict[str, Dict[str, Any]] = {}
        for f in c.get("feeds") or []:
            at = self._run_final(f["run"])
            u = ch[at] if at >= 0 else None
            if not u or u["state"] != "passed" or not u.get("checkpoint"):
                self._pause(max(at, 0), "upstream_missing", "Trainer %s has no checkpoint from this flow" % f["run"])
                return None
            if f["run"] in sources:
                continue
            ck = u["checkpoint"]
            now = _hash(_path_of(ck["object"]))
            if not now or now["sha256"] != ck["sha256"]:
                self._pause(at, "upstream_missing", "Trainer %s's checkpoint %s was replaced or removed since this "
                                                    "flow read it" % (f["run"], ck["file"]))
                return None
            src = {"bundle_id": u["bundle_id"], "deploy_meta": None, "manifest": None,
                   "checkpoint": {"object": ck["object"], "file": ck["file"], "sha256": now["sha256"],
                                  "bytes": now["bytes"]}}
            if any(x["run"] == f["run"] and x["port"] == "policy" for x in c.get("feeds") or []):
                mdir = Path(u["_meta_dir"]) if u.get("_meta_dir") else None
                src["deploy_meta"] = _read_json(mdir / "deploy_meta.json") if mdir else None
                src["manifest"] = _read_json(mdir / "manifest.json") if mdir else None
            sources[f["run"]] = src
        filled = apply_upstream(bundle, c, self.rec["pipeline_id"], sources)
        if not filled["ok"]:
            self._pause(self._run_final(filled["run"]), filled["reason"], filled["detail"],
                        criterion=filled["criterion"], value=filled["value"], threshold=filled["threshold"])
            return None
        out = filled["bundle"]
        for e in frozen_entries(out) or []:
            if isinstance(e, dict) and e.get("upstream") in sources:
                e[LOCAL_FIELD] = sources[e["upstream"]]["checkpoint"]["object"]
        resume = resume_of(out)
        if resume is not None and resume.get("upstream") in sources and any(
                x["port"] == "start" and x["run"] == resume.get("upstream") for x in c.get("feeds") or []):
            resume["ref"] = sources[resume["upstream"]]["checkpoint"]["object"]
            resume["object"] = None
        return out

    # --- user actions --------------------------------------------------------
    def action(self, act: Any, mode: Any = None) -> Dict[str, Any]:
        with self.lock:
            rec = self.rec
            if act not in ("continue", "retrain", "stop"):
                raise FlowError(400, "invalid_request", "action must be continue, retrain or stop")
            if self.terminal():
                if act == "stop":
                    return self.status()
                raise FlowError(409, "pipeline_finished", "this pipeline has finished")
            if act == "stop":
                self.stop_all()
                return self.status()
            pause = rec.get("pause")
            if rec["state"] != "paused" or not pause or act not in pause["actions"]:
                raise FlowError(409, "action_unavailable", "%s is not offered now" % act)
            child = rec["children"][pause["child"]]
            if act == "retrain":
                child.update({"state": "pending", "attempt": child["attempt"] + 1, "run_id": None,
                              "session_id": None, "queue_id": None, "started_at": None, "ended_at": None,
                              "gate": None, "checkpoint": None, "end": None, "export": None, "reuse": None,
                              "reused": False})
                for k in ("_run_dir", "_meta_dir", "_launching"):
                    child.pop(k, None)
                rec["current"] = pause["child"]
            elif pause["reason"] == "gate_failed":
                child["state"] = "passed"
                if child.get("gate"):
                    child["gate"]["continued"] = True
                rec["current"] = self._next_index(pause["child"])
            else:
                child["state"] = "pending"
                child["run_id"] = None
                rec["retry_count"] = 0
            rec["pause"] = None
            rec["state"] = "running"
            self.save()
        self.wake()
        return self.status()

    def stop_all(self) -> None:
        now = _now()
        for c in self.rec["children"]:
            if c["state"] in ("queued", "running") and c.get("run_id"):
                self.mgr.stop_run(c["run_id"])
                c["state"] = "cancelled"
                c["ended_at"] = c.get("ended_at") or now
            elif c["state"] in ("pending", "queued", "running"):
                c["state"] = "cancelled"
            c.pop("_launching", None)
        self.rec["state"] = "stopped"
        self.rec["pause"] = None
        self.save()
        self.wake()


# ---------------------------------------------------------------------------
# The manager: every flow of this daemon
# ---------------------------------------------------------------------------
class FlowManager:
    """Owns the flows on this machine. ``threads=False`` runs no workers (tests drive ``Flow.pump_once``)."""

    def __init__(self, ctx, *, threads: bool = True,
                 launcher: Optional[Callable[[Dict[str, Any], Optional[str]], Path]] = None):
        self.ctx = ctx
        self.threads = threads
        self.flows: Dict[str, Flow] = {}
        self._lock = threading.RLock()
        self.launcher = launcher or self._launch_child
        self._hooked = False
        self._loaded = False
        # Runs whose `_finish` is over (the runner's on_finish hook): settled, even while the pump thread unwinds.
        self._finished: set = set()

    # --- the runner seam -----------------------------------------------------
    def runner(self):
        r = self.ctx.get_runner()
        if not self._hooked:
            hooks = getattr(r, "on_finish", None)
            if isinstance(hooks, list):
                hooks.append(self._on_run_finish)
            self._hooked = True
        return r

    def _on_run_finish(self, run_id: str, _status: str) -> None:
        self._finished.add(run_id)
        for f in list(self.flows.values()):
            if f.owns(run_id):
                f.wake()

    def tracking(self, run_id: str) -> bool:
        if run_id in self._finished:
            return False
        r = self.runner()
        fn = getattr(r, "is_tracking", None)
        return bool(fn(run_id) if fn else r.is_active(run_id))

    def stop_run(self, run_id: str) -> None:
        try:
            self.runner().stop(run_id)
        except Exception as exc:  # noqa: BLE001 - a stop that could not reach the run is reported, not fatal
            self.note("[helper] could not stop %s: %s" % (run_id, exc))

    def reattach(self, run_id: str, rj: Dict[str, Any], run_dir: Path) -> bool:
        from . import bundle as _bundle

        try:
            mrun = _bundle.adopt_run(self.ctx.cfg, self.ctx.paired_uid, run_id)
            return bool(self.runner().reattach_remote(mrun, rj))
        except Exception as exc:  # noqa: BLE001 - a failed re-adoption is reported as a stale run
            self.note("[helper] could not re-attach %s: %s" % (run_id, exc))
            return False

    def _launch_child(self, bundle: Dict[str, Any], target: Optional[str]) -> Path:
        """One child through the single-run path: precheck -> materialize -> start / start_remote."""
        from . import bundle as _bundle

        run = _bundle.materialize(bundle, self.ctx.paired_uid, self.ctx.cfg)
        # Registered like a page-started run, so stop-run / start-sim reach it by id.
        self.ctx.runs[run.run_id] = {"run": run}
        runner = self.runner()
        if target:
            from . import compute

            creds = compute.fetch_target_secret(str(target), self.ctx.cfg)
            runner.start_remote(run, str(target), creds)
        else:
            runner.start(run)
        return run.run_dir

    # --- narration / events --------------------------------------------------
    def note(self, line: str) -> None:
        try:
            self.ctx.note(line)
        except Exception:  # noqa: BLE001
            pass

    def emit_status(self, flow: Flow) -> None:
        from . import protocol

        try:
            self.ctx.emit(protocol.make_event(protocol.Verb.FLOW_STATUS, flow.status()))
        except Exception:  # noqa: BLE001 - a dropped status frame is recovered by sync-runs
            pass

    # --- loading -------------------------------------------------------------
    def load(self) -> None:
        """Re-read every flow on disk once (daemon start): unfinished ones resume."""
        with self._lock:
            if self._loaded:
                return
            self._loaded = True
            root = flows_root(self.ctx.cfg)
            if not root.is_dir():
                return
            for d in sorted(root.iterdir()):
                rec = _read_json(d / "state.json")
                if not rec or rec.get("pipeline_id") != d.name or rec.get("schema") != PIPELINE_STATUS_SCHEMA:
                    continue
                if rec.get("_owner") and self.ctx.paired_uid and rec["_owner"] != self.ctx.paired_uid:
                    continue
                f = Flow(self, rec)
                f._last_status = json.dumps(status_of({**rec, "seq": 0, "updated_at": ""}), sort_keys=True)
                self.flows[rec["pipeline_id"]] = f
                if f.terminal():
                    continue
                for c in rec["children"]:
                    # Launching when the daemon went down: settled by reconcile (or dispatched again).
                    if c.pop("_launching", None):
                        if c.get("run_id"):
                            c["state"] = "running"
                        else:
                            c["state"] = "pending"
                self.runner()
                f.start_worker()

    def statuses(self, project: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
        self.load()
        out = []
        for f in list(self.flows.values()):
            with f.lock:
                if not project or f.rec["project"] == project:
                    out.append(f.status())
        out.sort(key=lambda s: s.get("updated_at") or "", reverse=True)
        return out[: max(1, int(limit))]

    def get(self, flow_id: str) -> Flow:
        self.load()
        f = self.flows.get(str(flow_id or ""))
        if f is None:
            raise FlowError(404, "not_found", "no such pipeline on this machine")
        return f

    # --- start ---------------------------------------------------------------
    def prepare(self, payload: Any) -> Dict[str, Any]:
        """Everything that can refuse a start before the person at this machine is asked. Returns
        ``{existing: status}`` for a start already held, else ``{plan}``; raises FlowError."""
        from . import bundle as _bundle
        from . import lanes
        from .errors import UnitportError
        from .policies import refuse_local_sources

        self.load()
        target = None
        t = payload.get("target") if isinstance(payload, dict) else None
        if t:
            target = str(t.get("target_id") if isinstance(t, dict) else t or "")
            if not target:
                raise FlowError(400, "invalid_request", "the target names no target_id")
        lane = lanes.LANE_SSH if target else lanes.LANE_LOCAL
        v = validate_flow_start(payload, lanes.fills(lane))
        if not v["ok"]:
            raise FlowError(v["status"], v["error"], v["message"])
        existing = self.flows.get(v["pipeline_id"])
        if existing is not None:
            return {"existing": existing}
        for f in self.flows.values():
            if f.rec["project"] == v["project"] and not f.terminal():
                raise FlowError(409, "already_running", "this canvas has a training pipeline in progress")
        size = len(json.dumps([c["bundle"] for c in v["children"]]))
        if size > MAX_TOTAL_BYTES:
            raise FlowError(413, "invalid_request",
                            "the pipeline's bundles are %d bytes; at most %d" % (size, MAX_TOTAL_BYTES))
        raw = payload["children"]
        for i, c in enumerate(v["children"]):
            b = dict(c["bundle"])
            b.setdefault("run_id", "flow-child")
            try:
                _bundle.precheck(b, self.ctx.paired_uid)
                refuse_local_sources((c["bundle"].get("spec") or {}).get("launch"))
                c["signed"] = signed_refs(c["bundle"])
            except FlowError as exc:
                raise FlowError(exc.status, exc.error, "child %d: %s" % (i, exc.message))
            except UnitportError as exc:
                raise FlowError(400, "invalid_request", "child %d: %s" % (i, exc))
            if c["reuse"]:
                urls = (raw[i].get("reuse") or {}).get("urls")
                if not isinstance(urls, dict) or not _is_http(urls.get("checkpoint")):
                    raise FlowError(400, "invalid_request",
                                    "child %d: a reused Trainer needs a download link for its checkpoint" % i)
                for k in ("deploy_meta", "manifest"):
                    if urls.get(k) is not None and not _is_http(urls.get(k)):
                        raise FlowError(400, "invalid_request", "child %d: reuse.urls.%s is not a link" % (i, k))
                c["reuse_urls"] = {k: urls.get(k) for k in ("checkpoint", "deploy_meta", "manifest")}
        return {"plan": v, "target": target}

    def start(self, prepared: Dict[str, Any]) -> Flow:
        """Persist and start an allowed flow: pin every reused upstream first; a replaced one refuses the start and
        leaves nothing behind."""
        import shutil

        v = prepared["plan"]
        fid = v["pipeline_id"]
        now = _now()
        rec: Dict[str, Any] = {
            "schema": PIPELINE_STATUS_SCHEMA, "pipeline_id": fid, "project": v["project"],
            "doc_digest": v["doc_digest"], "state": "running", "current": 0, "seq": 0, "updated_at": now,
            "created_at": now, "pause": None, "flow": v["flow"], "retry_count": 0,
            "_owner": self.ctx.paired_uid, "_target": prepared.get("target"),
            "children": [{
                "kind": c["kind"], "key": c["key"], "run": c["run"], "feeds": c["feeds"], "reuse": c["reuse"],
                "reused": False, "items": c["items"], "doc_digest": c["doc_digest"], "bundle_id": c["bundle_id"],
                "needs": c["needs"], "state": "pending", "attempt": 1, "run_id": None, "session_id": None,
                "queue_id": None, "started_at": None, "ended_at": None, "gate": None, "checkpoint": None,
                "end": None, "export": None, "_signed": c.get("signed") or [],
            } for c in v["children"]],
        }
        flow = Flow(self, rec)
        try:
            for i, c in enumerate(v["children"]):
                _write_json(flow.dir / "bundles" / ("%d.json" % i), c["bundle"])
            for i, c in enumerate(v["children"]):
                if c["reuse"]:
                    self._pin_reused(flow, i, c)
        except BaseException:
            shutil.rmtree(flow.dir, ignore_errors=True)
            shutil.rmtree(scratch_root(self.ctx.cfg, fid), ignore_errors=True)
            raise
        while rec["current"] is not None and rec["children"][rec["current"]]["state"] == "passed":
            rec["current"] = flow._next_index(rec["current"])
        with self._lock:
            self.flows[fid] = flow
        flow.save()
        self.runner()
        flow.start_worker()
        return flow

    def _pin_reused(self, flow: Flow, i: int, c: Dict[str, Any]) -> None:
        """Download a reused upstream's checkpoint (must hash to the page's sha256) and its deploy record."""
        from .motions import _download

        child = flow.rec["children"][i]
        reuse = c["reuse"]
        urls = c["reuse_urls"]
        d = scratch_root(self.ctx.cfg, flow.rec["pipeline_id"]) / str(i)
        d.mkdir(parents=True, exist_ok=True)
        dest = d / reuse["file"]
        missing = FlowError(409, "upstream_missing", "the trained checkpoint %s of Trainer %s was replaced or "
                                                     "removed; train it again" % (reuse["file"], c["run"]))
        try:
            _download(urls["checkpoint"], dest, uri="checkpoint://" + reuse["file"], note=lambda _m: None)
        except Exception as exc:  # noqa: BLE001
            if re.search(r"HTTP 4\d\d", str(exc)):
                raise missing
            raise FlowError(503, "check_failed", "a trained Trainer's checkpoint could not be read; nothing was "
                                                 "started")
        hashed = _hash(dest)
        if not hashed or hashed["sha256"] != reuse["sha256"]:
            raise missing
        for k in ("deploy_meta", "manifest"):
            if not urls.get(k):
                continue
            jp = d / (k + ".json")
            try:
                _download(urls[k], jp, uri=k + "://" + c["run"], note=lambda _m: None)
            except Exception as exc:  # noqa: BLE001
                if re.search(r"HTTP 4\d\d", str(exc)):
                    continue
                raise FlowError(503, "check_failed", "a trained Trainer's checkpoint could not be read; nothing "
                                                     "was started")
            if _read_json(jp) is None:
                jp.unlink(missing_ok=True)
        child.update({"state": "passed", "reused": True, "gate": None, "_meta_dir": str(d),
                      "checkpoint": {"object": HELPER + dest.resolve().as_posix(), "file": reuse["file"],
                                     "sha256": hashed["sha256"], "bytes": hashed["bytes"], "layout_digest": None}})


def _protocol():
    from . import protocol

    return protocol


class LinkDown(Exception):
    """This machine is not connected to UnitPort right now (``ctx.request`` raises it); a renewal waits."""


def _is_http(v: Any) -> bool:
    return isinstance(v, str) and (v.startswith("https://") or v.startswith("http://"))


def answer(flow: Flow) -> Dict[str, Any]:
    """The start answer (``PipelineHub.answer``)."""
    rec = flow.rec
    cur = rec.get("current")
    c = rec["children"][cur] if cur is not None else None
    if c is not None and c["state"] == "queued":
        return {"pipeline_id": rec["pipeline_id"], "state": "queued", "current": cur, "queue_id": c.get("queue_id"),
                "position": None, "status": flow.status()}
    return {"pipeline_id": rec["pipeline_id"], "state": rec["state"], "current": cur,
            "run_id": c.get("run_id") if c else None, "session_id": c.get("session_id") if c else None,
            "status": flow.status()}


def confirm_rows(plan: Dict[str, Any], target: Optional[str]) -> List[Tuple[str, str]]:
    """What the one question for the whole flow lists: the project, where it runs, and every run in order."""
    rows: List[Tuple[str, str]] = [("project", plan["project"]),
                                   ("where", ("cloud server " + target) if target else "this machine"),
                                   ("runs", str(len(plan["children"])))]
    for n, c in enumerate(plan["children"], start=1):
        spec = (c["bundle"].get("spec") or {}) if isinstance(c["bundle"], dict) else {}
        what = str(spec.get("algorithm") or "?")
        if spec.get("max_iterations"):
            what += " · %s iterations" % spec.get("max_iterations")
        label = " · ".join(x for x in (c.get("run"), c.get("key"), c["kind"]) if x)
        rows.append(("%d." % n, label + (" · reused, not trained" if c["reuse"] else " · " + what)))
    return rows


__all__ = ["ACTIONS", "Flow", "FlowError", "FlowManager", "PIPELINE_STATUS_SCHEMA", "answer", "apply_upstream",
           "check_teachers", "confirm_rows", "judge_gate", "latest_checkpoint", "row_belongs", "status_of",
           "validate_flow_start"]
