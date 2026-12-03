# -*- coding: utf-8 -*-
"""Training Flow on this machine (training_flow_design.md §5.1, H1-H6).

Two halves:

* the pure twins (``validate_flow_start``, ``judge_gate``, ``apply_upstream``) replay every case of
  ``protocol/training_flow/cases.json``, the answers the relay's PipelineHub gives -- same messages, status codes
  and bundles, so the page reads one answer whichever machine runs the flow;
* the orchestrator runs against the real ``bundle.materialize`` and a fake runner: what it dispatches, what it
  reads back from the run dirs, how it pauses, what survives a daemon restart.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
from pathlib import Path

import pytest

from unitport import confirm, flow as F, policies, protocol, results, verbs
from unitport.bundle import MaterializedRun
from unitport.errors import RunError, VerbError
from unitport.runner import Runner

REPO = Path(__file__).resolve().parents[2]
# The case file is shared with the relay and lives in the UnitPort monorepo; a standalone checkout skips the replay.
_CASES_FILE = REPO / "protocol" / "training_flow" / "cases.json"
CASES = (json.loads(_CASES_FILE.read_text(encoding="utf-8")) if _CASES_FILE.is_file()
         else {"fill": [], "gate": [], "validate": []})
needs_cases = pytest.mark.skipif(not _CASES_FILE.is_file(), reason=f"shared case file not present at {_CASES_FILE}")
UID = "uid-me"
PID = "3f1c2a6e-0d7b-4c1e-9a55-1b2c3d4e5f60"


def D(c):
    return c * 64


def sha(b):
    return hashlib.sha256(b).hexdigest()


# ===========================================================================
# 1. The relay's answers, replayed
# ===========================================================================
@needs_cases
def test_the_case_file_is_not_vacuous():
    assert len(CASES["fill"]) >= 13 and len(CASES["gate"]) >= 9 and len(CASES["validate"]) >= 21
    assert any(not c["expect"]["ok"] for c in CASES["validate"]) and any(c["expect"]["ok"] for c in CASES["validate"])


@needs_cases
@pytest.mark.parametrize("case", CASES["fill"], ids=[c["name"] for c in CASES["fill"]])
def test_fill_case(case):
    got = F.apply_upstream(copy.deepcopy(case["bundle"]), case["child"], case["flow_id"],
                           copy.deepcopy(case["sources"]))
    assert got == case["expect"]


@needs_cases
@pytest.mark.parametrize("case", CASES["gate"], ids=[c["name"] for c in CASES["gate"]])
def test_gate_case(case):
    assert F.judge_gate(case["child"], case["report"], case["ckpt"]) == case["expect"]


@needs_cases
@pytest.mark.parametrize("case", CASES["validate"], ids=[c["name"] for c in CASES["validate"]])
def test_validate_case(case):
    r = F.validate_flow_start(copy.deepcopy(case["payload"]))
    if r["ok"]:
        got = {"ok": True, "runs": [[x["kind"], x["run"], x["key"]] for x in r["children"]],
               "reuse": [x["reuse"] for x in r["children"]], "feeds": [x["feeds"] for x in r["children"]]}
    else:
        got = {"ok": False, "status": r["status"], "error": r["error"], "message": r["message"]}
    assert got == case["expect"]


# ===========================================================================
# 2. The orchestrator
# ===========================================================================
class FakeRunner:
    def __init__(self):
        self.on_finish = []
        self.live = set()
        self.started = []
        self.stopped = []

    def start(self, run):
        rj = run.run_dir / "run.json"
        d = json.loads(rj.read_text(encoding="utf-8"))
        d["status"] = "running"
        rj.write_text(json.dumps(d), encoding="utf-8")
        self.live.add(run.run_id)
        self.started.append(run)
        return {"run_id": run.run_id}

    def is_active(self, rid):
        return rid in self.live

    def is_tracking(self, rid):
        return rid in self.live

    def stop(self, rid):
        self.stopped.append(rid)
        self.live.discard(rid)
        return True

    def reattach_remote(self, run, meta):
        return False


class Ctx:
    def __init__(self, ws):
        self.cfg = {"workspace": {"dir": str(ws)}}
        self.paired_uid = UID
        self.frames = []
        self.runs = {}
        self.notes = []
        self.asked = []
        self.answer = True
        self.runner = FakeRunner()
        self._flows = None

    def emit(self, frame):
        self.frames.append(frame)

    def note(self, line, *a, **k):
        self.notes.append(line)

    def stage(self, *a, **k):
        pass

    def get_runner(self):
        return self.runner

    def get_flows(self):
        if self._flows is None:
            self._flows = F.FlowManager(self, threads=False)
        return self._flows

    async def confirm(self, title, rows, warning, **k):
        self.asked.append((title, list(rows)))
        if not self.answer:
            raise confirm.ConfirmRefused("refused on your machine, so it was not done.")


def _bundle(launch=None, **extra):
    b = {"backend": "isaac_lab", "provenance": {"owner_uid": UID, "canvas_project": "go2"},
         "env_cfg": {"file_name": "unitport_env_cfg.py", "source": "import os\n"},
         "spec": {"algorithm": "PPO", "max_iterations": 10, "launch": launch or {"args": []}}}
    b.update(extra)
    return b


PIN = {"key": "lower", "role": "lower", "resource": "res_lower", "file": None, "object": None, "sha256": None,
       "bytes": None, "layout_digest": "L1", "upstream": "tr_steer", "upstream_doc_digest": D("5")}
RESUME = {"ref": "flow:tr_steer", "load_mode": "resume", "upstream": "tr_steer", "upstream_doc_digest": D("5"),
          "object": None, "name": None, "sha256": None, "bytes": None}


def _nav_bundle(start=False):
    launch = {"args": ["--unitport_frozen_policies", "{\"lower\":\"{{FROZEN_lower}}\"}"],
              "needs": {"frozen_policies": [dict(PIN)]}}
    if start:
        launch["resume"] = dict(RESUME)
    return _bundle(launch, deploy_meta={"run_digest": D("6"), "frozen_policies": {"policies": {"lower": {
        "resource": "res_lower", "file": None, "sha256": None, "upstream": "tr_steer",
        "upstream_doc_digest": D("5")}}}})


def payload(*, reuse=None, start=False, distill=False):
    steer = {"kind": "train", "run": "tr_steer", "items": ["s1"], "doc_digest": D("5"), "bundle_id": "go2.steer",
             "needs": ["config"], "feeds": [], "bundle": _bundle()}
    nav = {"kind": "train", "run": "node-trainer", "items": ["nav"], "doc_digest": D("6"), "bundle_id": "go2",
           "needs": ["config", "frozen_policies"], "feeds": [{"run": "tr_steer", "port": "policy"}],
           "bundle": _nav_bundle(start)}
    if start:
        nav["feeds"].append({"run": "tr_steer", "port": "start"})
        nav["needs"].append("checkpoint_storage")
    if reuse:
        steer["reuse"] = reuse
    children = [steer, nav]
    if distill:
        def expert(k, digest):
            return {"kind": "expert", "key": k, "run": "tr_steer", "items": ["ti_" + k], "doc_digest": digest,
                    "bundle_id": "go2.steer." + k, "needs": ["config"], "bundle": _bundle()}
        launch = {"args": ["--unitport_teachers", "{\"a\":\"{{TEACHER_a}}\",\"b\":\"{{TEACHER_b}}\"}"],
                  "needs": {"teacher_checkpoints": [
                      {"key": k, "expert": k, "expert_doc_digest": D("1" if k == "a" else "2"),
                       "layout_digest": "T" + k} for k in ("a", "b")]}}
        d = {"kind": "distill", "run": "tr_steer", "items": ["ti_a", "ti_b"], "doc_digest": D("5"),
             "bundle_id": "go2.steer", "needs": ["config", "teacher_checkpoints"], "feeds": [],
             "bundle": _bundle(launch, deploy_meta={"distill": {"teachers": {"a": {}, "b": {}}}})}
        children[0:1] = [expert("a", D("1")), expert("b", D("2")), d]
    return {"pipeline_id": PID, "project": "go2", "doc_digest": D("f"), "flow": {"output": "node-trainer"},
            "children": children}


def start(ctx, body=None):
    mgr = ctx.get_flows()
    prepared = mgr.prepare(body or payload())
    return mgr.start(prepared)


def finish(ctx, f, i, *, verdict="passed", layout="L1", run_digest=D("5"), it=9, data=b"W" * 64,
           status="completed", rc=0, export=True):
    """What `_finish` leaves behind for a finished run: checkpoint, exported bundle, run.json."""
    c = f.rec["children"][i]
    rid, rd = c["run_id"], Path(c["_run_dir"])
    if it is not None:
        (rd / ("model_%d.pt" % it)).write_bytes(data)
    if export:
        bdir = Path(ctx.cfg["workspace"]["dir"]) / "resource" / "bundles" / c["bundle_id"]
        bdir.mkdir(parents=True, exist_ok=True)
        per = [{"item": x, "verdict": verdict, "criteria_passed": 1, "criteria_total": 1} for x in c["items"]]
        crit = [{"item": x, "metric": "err", "value": 0.5, "passed": verdict != "failed",
                 "threshold": {"op": "<=", "v": 0.2}} for x in c["items"]]
        (bdir / "eval_report.json").write_text(json.dumps(
            {"run_id": rid, "checkpoint_iteration": it or 0, "per_item": per, "per_criterion": crit}))
        (bdir / "deploy_meta.json").write_text(json.dumps({"obs_layout": {"digest": layout},
                                                           "run_digest": run_digest}))
        (bdir / "manifest.json").write_text(json.dumps({
            "deploy_contract": {"observations": {"a": {"dim": 3}}, "sensors": []},
            "robot": {"joint_names": ["j1", "j2"]}}))
        (rd / "policy_results.json").write_text(json.dumps({"bundle_dir": str(bdir),
                                                            "files": [{"name": "policy.onnx"}]}))
    rj = rd / "run.json"
    d = json.loads(rj.read_text(encoding="utf-8"))
    d.update({"status": status, "returncode": rc})
    rj.write_text(json.dumps(d), encoding="utf-8")
    ctx.runner.live.discard(rid)
    for hook in ctx.runner.on_finish:
        hook(rid, status)


def launched(ctx, n):
    """The spec of the n-th run the flow started (what the runner fills and launches)."""
    return ctx.runner.started[n].spec


@pytest.fixture
def ctx(tmp_path, monkeypatch):
    monkeypatch.setenv("UNITPORT_HOME", str(tmp_path / "home"))
    return Ctx(tmp_path / "ws")


# --- the happy path -------------------------------------------------------------------------------------------
def test_a_two_run_flow_passes_and_fills_navigation_from_local_files(ctx):
    f = start(ctx)
    assert f.pump_once() is True
    assert len(ctx.runner.started) == 1 and f.rec["children"][0]["state"] == "running"
    finish(ctx, f, 0, data=b"STEER" * 20)
    assert f.pump_once() is True
    assert len(ctx.runner.started) == 2
    steer = f.rec["children"][0]
    assert steer["state"] == "passed" and steer["gate"]["verdict"] == "passed"
    ck_path = Path(steer["_run_dir"]) / "model_9.pt"
    assert steer["checkpoint"] == {"object": "helper://" + ck_path.resolve().as_posix(), "file": "model_9.pt",
                                   "sha256": sha(b"STEER" * 20), "bytes": 100, "layout_digest": "L1"}
    pin = launched(ctx, 1)["launch"]["needs"]["frozen_policies"][0]
    assert pin["local"] == steer["checkpoint"]["object"] and pin["sha256"] == sha(b"STEER" * 20)
    assert pin["file"] == "model_9.pt" and pin["bytes"] == 100
    assert ctx.runner.started[1].run_id == f.rec["children"][1]["run_id"]
    assert f.rec["children"][1]["run_id"] in ctx.runs, "stop-run reaches a flow child by id"
    finish(ctx, f, 1, verdict="failed")
    f.pump_once()
    assert f.rec["state"] == "done" and f.rec["children"][1]["state"] == "done", "the Output's run is not gated"
    assert f.rec["current"] is None and f.rec["pause"] is None


def test_the_stored_bundle_stays_as_the_page_sent_it(ctx):
    f = start(ctx)
    f.pump_once()
    finish(ctx, f, 0)
    f.pump_once()
    nav = json.loads((F.flows_root(ctx.cfg) / PID / "bundles" / "1.json").read_text())
    assert nav["spec"]["launch"]["needs"]["frozen_policies"][0]["sha256"] is None
    assert "local" not in nav["spec"]["launch"]["needs"]["frozen_policies"][0]


def test_status_events_are_the_relay_shape(ctx):
    f = start(ctx)
    f.pump_once()
    events = [x for x in ctx.frames if x.get("verb") == protocol.Verb.FLOW_STATUS]
    assert events, "every change is emitted"
    st = events[-1]["payload"]
    assert st["schema"] == "unitport.pipeline_status@1" and st["pipeline_id"] == PID
    assert set(st) == {"schema", "pipeline_id", "project", "doc_digest", "state", "current", "seq", "updated_at",
                       "created_at", "children", "pause", "flow"}
    assert set(st["children"][0]) == {"kind", "key", "run", "feeds", "reused", "items", "doc_digest", "bundle_id",
                                      "state", "attempt", "run_id", "session_id", "queue_id", "started_at",
                                      "ended_at", "gate", "checkpoint", "end", "export"}
    seqs = [e["payload"]["seq"] for e in events]
    assert seqs == sorted(set(seqs)), "seq moves only when the status changed"
    n, seq0 = len(events), f.rec["seq"]
    f.pump_once()
    assert f.rec["seq"] == seq0, "an unchanged status keeps its seq"
    assert len([x for x in ctx.frames if x.get("verb") == protocol.Verb.FLOW_STATUS]) == n, "no change, no event"


def test_a_start_point_becomes_a_local_seed(ctx):
    f = start(ctx, payload(start=True))
    f.pump_once()
    finish(ctx, f, 0)
    f.pump_once()
    resume = launched(ctx, 1)["launch"]["resume"]
    ck = f.rec["children"][0]["checkpoint"]
    assert resume["ref"] == ck["object"] and resume["object"] is None and resume["sha256"] == ck["sha256"]
    assert resume["name"] == "model_9.pt"


# --- pauses -----------------------------------------------------------------------------------------------------
def test_layout_drift_pauses_at_the_upstream(ctx):
    f = start(ctx)
    f.pump_once()
    finish(ctx, f, 0, layout="L2")
    assert f.pump_once() is False
    p = f.rec["pause"]
    assert f.rec["state"] == "paused" and p["child"] == 0 and p["reason"] == "upstream_layout_drift"
    assert p["actions"] == ["retrain", "stop"] and p["value"] == "L2" and p["threshold"] == "L1"
    assert p["detail"] == "Trainer tr_steer's observation layout is not the one this run was compiled against"
    assert len(ctx.runner.started) == 1


def test_a_failed_gate_offers_continue_and_continue_advances(ctx):
    f = start(ctx)
    f.pump_once()
    finish(ctx, f, 0, verdict="failed")
    f.pump_once()
    p = f.rec["pause"]
    assert p["reason"] == "gate_failed" and p["actions"] == ["continue", "retrain", "stop"]
    assert p["detail"] == "the evaluation failed s1: err" and p["value"] == 0.5
    f.action("continue")
    assert f.rec["children"][0]["gate"]["continued"] is True
    f.pump_once()
    assert len(ctx.runner.started) == 2


def test_a_replaced_checkpoint_pauses_the_downstream_dispatch(ctx):
    f = start(ctx)
    f.pump_once()
    finish(ctx, f, 0, data=b"A" * 50)
    f.pump_once()
    finish(ctx, f, 1, status="failed", rc=1, export=False, it=None)
    f.pump_once()
    assert f.rec["pause"]["reason"] == "run_failed" and f.rec["pause"]["child"] == 1
    (Path(f.rec["children"][0]["_run_dir"]) / "model_9.pt").write_bytes(b"B" * 50)
    f.action("retrain")
    assert f.pump_once() is False
    p = f.rec["pause"]
    assert p["reason"] == "upstream_missing" and p["child"] == 0 and p["actions"] == ["retrain", "stop"]
    assert p["detail"] == "Trainer tr_steer's checkpoint model_9.pt was replaced or removed since this flow read it"
    assert len(ctx.runner.started) == 2


def test_retrain_dispatches_the_upstream_again(ctx):
    f = start(ctx)
    f.pump_once()
    first = f.rec["children"][0]["run_id"]
    finish(ctx, f, 0, layout="L2")
    f.pump_once()
    f.action("retrain")
    c = f.rec["children"][0]
    assert c["state"] == "pending" and c["attempt"] == 2 and c["checkpoint"] is None and c["run_id"] is None
    f.pump_once()
    assert len(ctx.runner.started) == 2 and ctx.runner.started[1].run_id != first
    assert f.rec["children"][0]["state"] == "running" and f.rec["current"] == 0


def test_a_run_with_no_checkpoint_is_no_iterations(ctx):
    f = start(ctx)
    f.pump_once()
    finish(ctx, f, 0, status="failed", rc=0, export=False, it=None)
    f.pump_once()
    assert f.rec["pause"]["reason"] == "no_iterations" and f.rec["pause"]["actions"] == ["retrain", "stop"]


def test_actions_not_offered_are_refused(ctx):
    f = start(ctx)
    f.pump_once()
    with pytest.raises(F.FlowError) as e:
        f.action("continue")
    assert e.value.error == "action_unavailable" and e.value.status == 409
    with pytest.raises(F.FlowError) as e:
        f.action("explode")
    assert e.value.status == 400


# --- reuse -----------------------------------------------------------------------------------------------------
def _fake_download(files):
    def dl(url, dest, *, uri, note):
        if url not in files:
            raise RunError("HTTP 404 from storage")
        Path(dest).parent.mkdir(parents=True, exist_ok=True)
        Path(dest).write_bytes(files[url])
    return dl


def _reuse_payload(body):
    urls = {"checkpoint": "https://s.example/ck", "deploy_meta": "https://s.example/dm",
            "manifest": "https://s.example/mf"}
    return payload(reuse={"file": "model_5.pt", "sha256": sha(body), "urls": urls})


def test_reuse_pins_the_upstream_without_dispatching_it(ctx, monkeypatch):
    from unitport import motions

    body = b"OLD-STEER" * 10
    monkeypatch.setattr(motions, "_download", _fake_download({
        "https://s.example/ck": body,
        "https://s.example/dm": json.dumps({"obs_layout": {"digest": "L1"}, "run_digest": D("5")}).encode(),
        "https://s.example/mf": json.dumps({"deploy_contract": {"observations": {"a": {"dim": 3}}},
                                            "robot": {"joint_names": ["j1"]}}).encode()}))
    f = start(ctx, _reuse_payload(body))
    steer = f.rec["children"][0]
    assert steer["state"] == "passed" and steer["reused"] is True and f.rec["current"] == 1
    f.pump_once()
    assert len(ctx.runner.started) == 1, "a reused run is never trained"
    pin = launched(ctx, 0)["launch"]["needs"]["frozen_policies"][0]
    pinned = Path(pin["local"][len("helper://"):])
    assert pinned.read_bytes() == body and pin["sha256"] == sha(body)
    runs = Path(ctx.cfg["workspace"]["dir"]) / "training" / "runs"
    assert "_flow" in pinned.relative_to(runs.resolve()).parts
    assert results.find_checkpoints(runs) == [], "a pinned upstream is never anyone's output"


def test_a_replaced_reuse_refuses_the_start_and_leaves_nothing(ctx, monkeypatch):
    from unitport import motions

    monkeypatch.setattr(motions, "_download", _fake_download({"https://s.example/ck": b"SOMETHING ELSE"}))
    mgr = ctx.get_flows()
    prepared = mgr.prepare(_reuse_payload(b"OLD-STEER" * 10))
    with pytest.raises(F.FlowError) as e:
        mgr.start(prepared)
    assert e.value.error == "upstream_missing" and e.value.status == 409
    assert e.value.message == ("the trained checkpoint model_5.pt of Trainer tr_steer was replaced or removed; "
                               "train it again")
    assert not (F.flows_root(ctx.cfg) / PID).exists() and not F.scratch_root(ctx.cfg, PID).exists()
    assert mgr.flows == {} and ctx.runner.started == []


def test_a_gone_reuse_is_upstream_missing_too(ctx, monkeypatch):
    from unitport import motions

    monkeypatch.setattr(motions, "_download", _fake_download({}))
    mgr = ctx.get_flows()
    with pytest.raises(F.FlowError) as e:
        mgr.start(mgr.prepare(_reuse_payload(b"X")))
    assert e.value.error == "upstream_missing"


def test_reuse_needs_a_signed_link(ctx):
    body = payload(reuse={"file": "model_5.pt", "sha256": D("1"), "urls": {"checkpoint": "file:///etc/passwd"}})
    with pytest.raises(F.FlowError) as e:
        ctx.get_flows().prepare(body)
    assert e.value.status == 400


# --- distillation teachers -----------------------------------------------------------------------------------------
def test_a_distill_run_reads_its_experts_from_this_flow(ctx):
    f = start(ctx, payload(distill=True))
    f.pump_once()
    finish(ctx, f, 0, layout="Ta", data=b"a" * 10)
    f.pump_once()
    finish(ctx, f, 1, layout="Tb", data=b"b" * 10)
    f.pump_once()
    assert len(ctx.runner.started) == 3
    pins = {e["key"]: e for e in launched(ctx, 2)["launch"]["needs"]["teacher_checkpoints"]}
    assert pins["a"]["sha256"] == sha(b"a" * 10)
    assert pins["a"]["local"] == f.rec["children"][0]["checkpoint"]["object"]
    assert pins["b"]["resource"] == "go2.steer.b"


def test_an_expert_with_another_layout_pauses_the_distillation(ctx):
    f = start(ctx, payload(distill=True))
    f.pump_once()
    finish(ctx, f, 0, layout="Ta")
    f.pump_once()
    finish(ctx, f, 1, layout="WRONG")
    f.pump_once()
    p = f.rec["pause"]
    assert p["reason"] == "teacher_layout_drift" and p["child"] == 1
    assert p["detail"] == "expert b's observation layout is not the one the distillation was compiled against"


# --- the daemon restarts ------------------------------------------------------------------------------------------
def test_a_flow_is_reread_from_disk_and_a_lost_run_is_reported_honestly(ctx, tmp_path):
    f = start(ctx)
    f.pump_once()
    ctx2 = Ctx(tmp_path / "ws")
    mgr2 = ctx2.get_flows()
    mgr2.load()
    f2 = mgr2.get(PID)
    assert f2.rec["children"][0]["state"] == "running"
    f2.pump_once()
    p = f2.rec["pause"]
    assert p["reason"] == "run_failed" and p["value"] == "stale" and "no longer attached" in p["detail"]
    assert f2.rec["children"][0]["end"]["status"] == "stale"


def test_a_run_that_finished_while_the_daemon_was_down_resumes_the_flow(ctx, tmp_path):
    f = start(ctx)
    f.pump_once()
    finish(ctx, f, 0)
    ctx2 = Ctx(tmp_path / "ws")
    f2 = ctx2.get_flows().get(PID)
    f2.pump_once()
    assert f2.rec["children"][0]["state"] == "passed" and len(ctx2.runner.started) == 1
    assert ctx2.runner.started[0].run_id == f2.rec["children"][1]["run_id"]
    assert f2.rec["seq"] > f.rec["seq"], "seq keeps counting across the restart"


# --- stop ------------------------------------------------------------------------------------------------------
def test_stop_cancels_the_running_run_and_the_rest(ctx):
    f = start(ctx)
    f.pump_once()
    rid = f.rec["children"][0]["run_id"]
    st = f.action("stop")
    assert ctx.runner.stopped == [rid]
    assert st["state"] == "stopped" and [c["state"] for c in st["children"]] == ["cancelled", "cancelled"]
    assert f.action("stop")["state"] == "stopped", "stopping a stopped flow is not an error"
    with pytest.raises(F.FlowError) as e:
        f.action("retrain")
    assert e.value.error == "pipeline_finished"
    assert f.pump_once() is False and len(ctx.runner.started) == 1


# --- start refusals --------------------------------------------------------------------------------------------
def test_a_second_flow_of_the_same_project_is_refused_and_a_repeat_is_idempotent(ctx):
    f = start(ctx)
    mgr = ctx.get_flows()
    assert mgr.prepare(payload())["existing"] is f
    other = payload()
    other["pipeline_id"] = "3f1c2a6e-0d7b-4c1e-9a55-1b2c3d4e5f61"
    with pytest.raises(F.FlowError) as e:
        mgr.prepare(other)
    assert e.value.error == "already_running" and e.value.status == 409


def test_a_page_sent_local_source_is_refused(ctx):
    body = payload()
    body["children"][1]["bundle"]["spec"]["launch"]["needs"]["frozen_policies"][0]["local"] = "helper://C:/x.pt"
    with pytest.raises(F.FlowError) as e:
        ctx.get_flows().prepare(body)
    assert e.value.status == 400 and "on this machine by path" in e.value.message


def test_receive_bundle_refuses_a_local_source_before_asking(ctx):
    b = _bundle({"args": [], "needs": {"teacher_checkpoints": [{"key": "a", "local": "helper://C:/x.pt"}]}})
    b["run_id"] = "run-1-abc"
    env = protocol.make_req("receive-bundle", "id-1", b, run_id="run-1-abc")
    with pytest.raises(VerbError):
        asyncio.run(verbs._handle_receive_bundle(ctx, env))
    assert ctx.asked == []


def test_a_child_of_another_account_is_refused(ctx):
    body = payload()
    body["children"][0]["bundle"]["provenance"]["owner_uid"] = "someone-else"
    with pytest.raises(F.FlowError) as e:
        ctx.get_flows().prepare(body)
    assert e.value.status == 400 and "child 0" in e.value.message


# --- the verbs -------------------------------------------------------------------------------------------------
def test_start_flow_asks_once_for_the_whole_flow(ctx):
    env = protocol.make_req("start-flow", "id-1", payload())
    res = asyncio.run(verbs._handle_start_flow(ctx, env))
    assert res["payload"]["ok"] is True and res["payload"]["pipeline_id"] == PID
    assert res["payload"]["status"]["schema"] == "unitport.pipeline_status@1"
    assert len(ctx.asked) == 1
    rows = dict(ctx.asked[0][1])
    assert rows["project"] == "go2" and rows["runs"] == "2"
    assert "tr_steer" in rows["1."] and "node-trainer" in rows["2."]
    again = asyncio.run(verbs._handle_start_flow(ctx, env))
    assert again["payload"]["pipeline_id"] == PID and len(ctx.asked) == 1, "a repeated start is not asked again"


def test_a_refused_flow_leaves_nothing(ctx):
    ctx.answer = False
    with pytest.raises(confirm.ConfirmRefused):
        asyncio.run(verbs._handle_start_flow(ctx, protocol.make_req("start-flow", "id-1", payload())))
    assert not F.flows_root(ctx.cfg).exists() and ctx.runner.started == []


def test_a_refusal_carries_the_relays_code_and_status(ctx):
    body = payload()
    body["children"].reverse()
    res = asyncio.run(verbs._handle_start_flow(ctx, protocol.make_req("start-flow", "id-1", body)))
    assert res["ok"] is False and res["payload"]["status"] == 422
    assert res["payload"]["error"]["code"] == "pipeline_child_mismatch"
    assert ctx.asked == []


def test_flow_action_verb(ctx):
    f = start(ctx)
    f.pump_once()
    res = asyncio.run(verbs._handle_flow_action(ctx, protocol.make_req(
        "flow-action", "id-2", {"pipeline_id": PID, "action": "stop"})))
    assert res["payload"]["status"]["state"] == "stopped"
    res = asyncio.run(verbs._handle_flow_action(ctx, protocol.make_req(
        "flow-action", "id-3", {"pipeline_id": "nope", "action": "stop"})))
    assert res["ok"] is False and res["payload"]["status"] == 404


def test_flow_children_persist_like_single_runs_and_sync_runs_lists_the_flow(ctx):
    """H5: a child is an ordinary run dir; sync-runs lists it next to the flow."""
    f = start(ctx)
    f.pump_once()
    finish(ctx, f, 0)
    f.pump_once()
    res = asyncio.run(verbs._handle_sync_runs(ctx, protocol.make_req("sync-runs", "id-4", {"project": "go2"})))
    ids = {r["run_id"] for r in res["payload"]["runs"]}
    assert {c["run_id"] for c in f.rec["children"]} <= ids
    assert [x["pipeline_id"] for x in res["payload"]["flows"]] == [PID]


def test_the_capability_is_advertised():
    from unitport import capabilities

    m = capabilities.build_manifest({"workspace": {"dir": "."}}, device_id="d")
    assert m["flows"]["status"] == "unitport.pipeline_status@1"
    assert {"start-flow", "flow-action"} <= set(m["verbs"])


# ===========================================================================
# 3. Policies a run reads: one family table, two sources
# ===========================================================================
def _runner(cfg):
    return Runner(type("Ctx", (), {"cfg": cfg, "emit": staticmethod(lambda *a, **k: None)})())


def _teacher_run(tmp_path, refs, rid="run-9"):
    run_dir = tmp_path / "training" / "runs" / "isaac_lab" / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    launch = {"args": ["--unitport_teachers", "{\"a\":\"{{TEACHER_a}}\"}"], "needs": {"teacher_checkpoints": refs}}
    return MaterializedRun(rid, "isaac_lab", run_dir, run_dir / "cfg.py", {"launch": launch})


def _upstream_pt(tmp_path, body=b"T" * 30):
    d = tmp_path / "training" / "runs" / "isaac_lab" / "run-up"
    d.mkdir(parents=True, exist_ok=True)
    pt = d / "model_9.pt"
    pt.write_bytes(body)
    return pt


@pytest.mark.parametrize("lane", ["helper", "docker"])
def test_a_local_teacher_is_staged_and_filled(tmp_path, lane):
    pt = _upstream_pt(tmp_path)
    cfg = {"workspace": {"dir": str(tmp_path)}}
    run = _teacher_run(tmp_path, [{"key": "a", "sha256": sha(b"T" * 30), "file": "model_9.pt",
                                   "local": "helper://" + pt.resolve().as_posix()}])
    args = _runner(cfg)._launch_args(run, "/work", lane)
    assert json.loads(args[1]) == {"a": "/work/_teachers/a/model_9.pt"}
    staged = run.run_dir / "_teachers" / "a" / "model_9.pt"
    assert staged.read_bytes() == b"T" * 30
    assert results.find_checkpoints(run.run_dir) == [], "a staged teacher is never this run's output"


def test_a_local_teacher_outside_the_run_tree_is_refused(tmp_path):
    out = tmp_path / "elsewhere"
    out.mkdir()
    pt = out / "model_9.pt"
    pt.write_bytes(b"T")
    run = _teacher_run(tmp_path, [{"key": "a", "sha256": sha(b"T"), "local": "helper://" + pt.resolve().as_posix()}])
    with pytest.raises(Exception):
        _runner({"workspace": {"dir": str(tmp_path / "ws-other")}})._launch_args(run, "/work", "helper")
    assert not (run.run_dir / "_teachers" / "a" / "model_9.pt").exists()


def test_a_replaced_local_teacher_is_refused(tmp_path):
    pt = _upstream_pt(tmp_path)
    run = _teacher_run(tmp_path, [{"key": "a", "sha256": D("0"), "local": "helper://" + pt.resolve().as_posix()}])
    with pytest.raises(RunError) as e:
        _runner({"workspace": {"dir": str(tmp_path)}})._launch_args(run, "/work", "helper")
    assert "teacher_layout_drift" in str(e.value)


def test_a_teacher_flag_without_a_pin_is_refused(tmp_path):
    run = _teacher_run(tmp_path, [])
    with pytest.raises(RunError):
        _runner({"workspace": {"dir": str(tmp_path)}})._launch_args(run, "/work", "helper")


def test_a_library_lower_policy_still_downloads(tmp_path, monkeypatch):
    from unitport import motions

    monkeypatch.setattr(motions, "_download", _fake_download({"https://s.example/p": b"P" * 9}))
    run_dir = tmp_path / "training" / "runs" / "isaac_lab" / "run-7"
    run_dir.mkdir(parents=True)
    launch = {"args": ["--unitport_frozen_policies", "{\"lower\":\"{{FROZEN_lower}}\"}"],
              "needs": {"frozen_policies": [{"key": "lower", "role": "lower", "sha256": sha(b"P" * 9),
                                             "file": "model_3.pt", "url": "https://s.example/p"}]}}
    run = MaterializedRun("run-7", "isaac_lab", run_dir, run_dir / "cfg.py", {"launch": launch})
    args = _runner({"workspace": {"dir": str(tmp_path)}})._launch_args(run, "/w", "helper")
    assert json.loads(args[1]) == {"lower": "/w/_frozen/lower/model_3.pt"}


def test_policy_families_mirror_the_agent():
    assert set(policies.FAMILIES) == {"frozen_policies", "teacher_checkpoints"}
    assert policies.FAMILIES["teacher_checkpoints"]["flag"] == "--unitport_teachers"
    assert policies.FAMILIES["teacher_checkpoints"]["prefix"] == "{{TEACHER_"
    with pytest.raises(VerbError):
        policies.refuse_local_sources({"needs": {"frozen_policies": [{"key": "lower", "local": "x"}]}})
    policies.refuse_local_sources({"needs": {"frozen_policies": [{"key": "lower", "url": "https://x"}]}})


def _seed_run(tmp_path, want):
    pt = _upstream_pt(tmp_path, b"S" * 12)
    run_dir = tmp_path / "training" / "runs" / "isaac_lab" / "run-5"
    run_dir.mkdir(parents=True, exist_ok=True)
    launch = {"args": ["--load_run", "{{CKPT_DIR}}", "--checkpoint", "{{CKPT_FILE}}"],
              "resume": {"ref": "helper://" + pt.resolve().as_posix(), "object": None, "sha256": want,
                         "load_mode": "resume"}}
    return pt, MaterializedRun("run-5", "isaac_lab", run_dir, run_dir / "cfg.py", {"launch": launch})


def test_a_local_seed_is_held_to_its_checksum(tmp_path):
    cfg = {"workspace": {"dir": str(tmp_path)}}
    pt, run = _seed_run(tmp_path, sha(b"S" * 12))
    args = _runner(cfg)._launch_args(run, "/w", "helper")
    assert args[1] == pt.resolve().parent.as_posix() and args[3] == "model_9.pt"
    _pt, run = _seed_run(tmp_path, D("0"))
    with pytest.raises(RunError) as e:
        _runner(cfg)._launch_args(run, "/w", "helper")
    assert "replaced since" in str(e.value)


# ===========================================================================
# 4. Renewing the page's download links before every dispatch (sign-inputs)
# ===========================================================================
def _signing(ctx, answer=None):
    """A link whose relay answers sign-inputs; ``answer(objects)`` overrides the default (sign everything)."""
    ctx.sign_calls = []

    def request(verb, payload, timeout=60.0):
        assert verb == protocol.Verb.SIGN_INPUTS
        ctx.sign_calls.append(payload)
        if answer is not None:
            return answer(payload["objects"])
        return {"kind": "res", "ok": True,
                "payload": {"urls": {o: "https://fresh.example/" + o for o in payload["objects"]}, "refused": {}}}
    ctx.request = request


def _with_inputs(body):
    """Both children read a robot USD and a motion clip the page signed."""
    for c in body["children"]:
        spec = c["bundle"]["spec"]
        spec["robot_usd"] = {"object": "resource/robot_assets/go2/go2.usd", "name": "go2.usd", "sha256": D("7"),
                             "bytes": 9, "url": "https://stale.example/usd"}
        spec["launch"]["motion_refs"] = [{"uri": "storage://user-data/uid-me/web/resource/motions/a.npz",
                                          "object": "resource/motions/a.npz", "url": "https://stale.example/a"}]
    return body


def test_every_dispatch_renews_the_pages_links_first(ctx):
    _signing(ctx)
    f = start(ctx, _with_inputs(payload()))
    f.pump_once()
    finish(ctx, f, 0)
    f.pump_once()
    assert len(ctx.sign_calls) == 2, "one renewal per dispatched child"
    assert ctx.sign_calls[1] == {"pipeline_id": PID,
                                 "objects": ["resource/motions/a.npz", "resource/robot_assets/go2/go2.usd"]}
    for n in (0, 1):
        spec = launched(ctx, n)
        assert spec["robot_usd"]["url"] == "https://fresh.example/resource/robot_assets/go2/go2.usd"
        assert spec["launch"]["motion_refs"][0]["url"] == "https://fresh.example/resource/motions/a.npz"
    stored = json.loads((F.flows_root(ctx.cfg) / PID / "bundles" / "1.json").read_text())
    assert "fresh" not in json.dumps(stored), "grants are never written to the flow's own files"


def test_a_refused_object_pauses_naming_it_and_nothing_is_dispatched(ctx):
    _signing(ctx, lambda objs: {"kind": "res", "ok": True, "payload": {
        "urls": {"resource/motions/a.npz": "https://fresh.example/a"},
        "refused": {"resource/robot_assets/go2/go2.usd": "sign read failed (HTTP 400) not_found"}}})
    f = start(ctx, _with_inputs(payload()))
    assert f.pump_once() is False
    p = f.rec["pause"]
    assert p["reason"] == "bundle_unreadable" and p["child"] == 0 and p["actions"] == ["continue", "retrain", "stop"]
    assert "resource/robot_assets/go2/go2.usd" in p["detail"] and "not_found" in p["detail"]
    assert ctx.runner.started == [] and f.rec["children"][0]["state"] == "pending"
    _signing(ctx)
    f.action("continue")
    assert f.pump_once() is True and len(ctx.runner.started) == 1


def test_a_relay_that_refuses_the_request_pauses_too(ctx):
    _signing(ctx, lambda objs: {"kind": "res", "ok": False, "payload": {"error": {
        "code": "forbidden", "message": "verb not permitted helper to cloud: sign-inputs"}}})
    f = start(ctx, _with_inputs(payload()))
    f.pump_once()
    assert f.rec["pause"]["reason"] == "bundle_unreadable"
    assert "verb not permitted" in f.rec["pause"]["detail"] and ctx.runner.started == []


def test_no_link_waits_and_never_dispatches_a_dead_link(ctx):
    def down(verb, payload, timeout=60.0):
        raise F.LinkDown("this machine is not connected to UnitPort right now")
    ctx.request = down
    f = start(ctx, _with_inputs(payload()))
    assert f.pump_once() is False and f.pump_once() is False
    assert ctx.runner.started == [] and f.rec["pause"] is None and f.rec["state"] == "running"
    assert len([n for n in ctx.notes if "waits for the link" in n]) == 2, "one note per attempt"
    _signing(ctx)
    assert f.pump_once() is True and len(ctx.runner.started) == 1


def test_a_link_with_no_storage_object_is_refused_at_start(ctx):
    body = payload()
    body["children"][1]["bundle"]["spec"]["robot_usd"] = {"name": "go2.usd", "url": "https://stale.example/usd"}
    with pytest.raises(F.FlowError) as e:
        ctx.get_flows().prepare(body)
    assert e.value.status == 400 and e.value.message.startswith("child 1: spec/robot_usd carries a download link")


def test_a_child_with_no_page_links_asks_nothing(ctx):
    _signing(ctx)
    f = start(ctx)
    f.pump_once()
    assert ctx.sign_calls == [] and len(ctx.runner.started) == 1


def test_the_link_request_waits_for_its_answer_and_fails_without_a_link(tmp_path, monkeypatch):
    import threading

    monkeypatch.setenv("UNITPORT_HOME", str(tmp_path / "home"))
    hctx = verbs.HelperContext(cfg={"workspace": {"dir": str(tmp_path / "ws")}}, device_id="dev-test")
    with pytest.raises(F.LinkDown):
        hctx.request(protocol.Verb.SIGN_INPUTS, {"objects": ["resource/motions/a.npz"]}, timeout=1)
    loop = asyncio.new_event_loop()
    t = threading.Thread(target=loop.run_forever, daemon=True)
    t.start()
    sent = []

    def emit(frame):
        sent.append(frame)
        res = {"v": 1, "kind": "res", "id": frame["id"], "ok": True, "payload": {"urls": {"a": "https://x"}}}
        loop.call_soon_threadsafe(lambda: hctx.pending[frame["id"]].set_result(res))
    hctx.emit, hctx.link_loop = emit, loop
    try:
        got = hctx.request(protocol.Verb.SIGN_INPUTS, {"objects": ["a"]}, timeout=5)
        assert got["payload"]["urls"] == {"a": "https://x"}
        assert sent[0]["kind"] == "req" and sent[0]["verb"] == "sign-inputs" and hctx.pending == {}
        hctx.emit = lambda frame: None
        with pytest.raises(F.LinkDown):
            hctx.request(protocol.Verb.SIGN_INPUTS, {"objects": ["a"]}, timeout=0.2)
        assert hctx.pending == {}, "an unanswered request does not stay registered"
    finally:
        loop.call_soon_threadsafe(loop.stop)
        t.join(5)


# ===========================================================================
# 5. A Composite / Distill pipeline with no flow
# ===========================================================================
def _pipeline_body():
    body = payload(distill=True)
    body.pop("flow")
    body["children"] = body["children"][:3]
    for c in body["children"]:
        c.pop("run", None)
        c.pop("feeds", None)
    return body


def test_a_plain_pipeline_trains_its_experts_then_distills_on_this_machine(ctx):
    res = asyncio.run(verbs._handle_start_flow(ctx, protocol.make_req("start-flow", "id-1", _pipeline_body())))
    assert res["payload"]["ok"] is True and res["payload"]["status"]["flow"] is None
    rows = dict(ctx.asked[0][1])
    assert rows["1."].startswith("a · expert") and rows["3."].startswith("distill")
    f = ctx.get_flows().get(PID)
    f.pump_once()
    finish(ctx, f, 0, layout="Ta", data=b"a" * 10)
    f.pump_once()
    finish(ctx, f, 1, layout="Tb", data=b"b" * 10)
    f.pump_once()
    pins = {e["key"]: e for e in launched(ctx, 2)["launch"]["needs"]["teacher_checkpoints"]}
    assert pins["b"]["local"] == f.rec["children"][1]["checkpoint"]["object"] and pins["b"]["sha256"] == sha(b"b" * 10)
    finish(ctx, f, 2, verdict="failed")
    f.pump_once()
    assert f.rec["state"] == "done", "the distillation is the last child and is not gated"


def test_a_plain_pipeline_is_not_given_flow_provenance(ctx, monkeypatch):
    seen = []
    monkeypatch.setattr(F, "apply_upstream", lambda *a, **k: seen.append(a) or {"ok": True, "bundle": a[0]})
    f = start(ctx, _pipeline_body())
    f.pump_once()
    assert seen == [] and len(ctx.runner.started) == 1, "no upstream runs, no deploy_meta.flow"
