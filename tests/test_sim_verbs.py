# -*- coding: utf-8 -*-
"""start-sim / stop-sim (simulation_design.md §4) — per-verb tests (C11 audit row).

Covers: gate admission, handler preconditions (run_id / materialized bundle /
engine), the fail-loud launcher-not-configured path, and the no-checkpoint
fail-loud default (never an empty playback).
"""

import asyncio

import pytest

from unitport import protocol, verbs
from unitport.errors import RunError, VerbError
from unitport.protocol import Verb
from unitport.runner import Runner


def _run_async(coro):
    return asyncio.get_event_loop_policy().new_event_loop().run_until_complete(coro)


def _ctx(tmp_path, cfg=None):
    ctx = verbs.HelperContext(cfg=cfg or {}, device_id="dev-test")
    return ctx


def test_gate_allows_sim_verbs():
    for verb in (Verb.START_SIM, Verb.STOP_SIM):
        env = protocol.make_req(verb, id="1", run_id="r1")
        assert protocol.assert_inbound_allowed(env) == verb


def test_start_sim_requires_run_id(tmp_path):
    ctx = _ctx(tmp_path)
    env = protocol.make_req(Verb.START_SIM, id="1", payload={"engine": "mujoco"})
    with pytest.raises(VerbError, match="run_id"):
        _run_async(verbs.handle_inbound(ctx, env))


def test_start_sim_unknown_run_fails_loud(tmp_path):
    # not in ctx.runs AND not persisted on disk → honest "not on this machine",
    # never a phantom sim session (the 2026-07-19 env.yaml incident).
    ctx = _ctx(tmp_path, cfg={"workspace": {"dir": str(tmp_path / "ws")}})
    ctx.paired_uid = "uid-1"
    env = protocol.make_req(Verb.START_SIM, id="1", run_id="ghost", payload={"engine": "mujoco"})
    with pytest.raises(VerbError, match="not found on this machine"):
        _run_async(verbs.handle_inbound(ctx, env))


def _persist_run(ws, run_id, owner="uid-1", backend="isaac_lab"):
    import json

    d = ws / "training" / "runs" / backend / run_id
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({
        "run_id": run_id, "backend": backend, "owner_uid": owner,
        "config_file": str(d / "unitport_env_cfg.py"), "status": "completed",
    }), encoding="utf-8")
    (d / "spec.json").write_text(json.dumps({"bundle_name": "go2 flat"}), encoding="utf-8")
    return d


def test_start_sim_adopts_persisted_run(tmp_path):
    # helper restarted since training → ctx.runs is empty, but the run lives on
    # disk. start-sim adopts it (then proceeds to the engine check, proving
    # adoption happened before the launch path).
    ws = tmp_path / "ws"
    d = _persist_run(ws, "run-77")
    ctx = _ctx(tmp_path, cfg={"workspace": {"dir": str(ws)}})
    ctx.paired_uid = "uid-1"
    env = protocol.make_req(Verb.START_SIM, id="1", run_id="run-77", payload={})
    with pytest.raises(VerbError, match="engine"):
        _run_async(verbs.handle_inbound(ctx, env))
    run = ctx.runs["run-77"]["run"]
    assert run.run_dir == d
    assert run.backend == "isaac_lab"
    assert run.spec.get("bundle_name") == "go2 flat"


def test_adopt_run_rejects_other_account(tmp_path):
    from unitport import bundle as _bundle
    from unitport.errors import SecurityError

    ws = tmp_path / "ws"
    _persist_run(ws, "run-88", owner="uid-OTHER")
    with pytest.raises(SecurityError):
        _bundle.adopt_run({"workspace": {"dir": str(ws)}}, "uid-1", "run-88")


def test_resolve_review_bundle_no_checkpoints_plain_error(tmp_path):
    # a materialized-but-never-trained dir must diagnose plainly, not trip
    # finalize's env.yaml FileNotFoundError.
    from unitport.bundle import MaterializedRun

    run_dir = tmp_path / "empty-run"
    run_dir.mkdir()
    run = MaterializedRun("sim-1", "isaac_lab", run_dir, run_dir / "unitport_env_cfg.py", {})
    ctx = _ctx(tmp_path)
    runner = Runner(ctx)
    with pytest.raises(RunError, match="no trained checkpoints"):
        runner._resolve_review_bundle(run)


def test_resolve_review_bundle_refuses_retired_backend(tmp_path):
    """start-sim on a run dir an OLDER helper materialized: adopt_run rebuilds it
    from run.json and still names the retired backend, so this arm is reachable.
    It must say RETIRED (D-P6), not just "needs an IsaacLab run"."""
    from unitport.bundle import MaterializedRun

    run_dir = tmp_path / "legacy-run"
    run_dir.mkdir()
    run = MaterializedRun("sim-2", "sb3_mujoco", run_dir, run_dir / "training_spec.json", {})
    runner = Runner(_ctx(tmp_path))
    with pytest.raises(RunError, match="retired") as exc:
        runner._resolve_review_bundle(run)
    assert "no exported policy" in str(exc.value)


def test_start_sim_requires_engine(tmp_path):
    ctx = _ctx(tmp_path)
    ctx.runs["r1"] = {"run": object()}
    env = protocol.make_req(Verb.START_SIM, id="1", run_id="r1", payload={})
    with pytest.raises(VerbError, match="engine"):
        _run_async(verbs.handle_inbound(ctx, env))


def test_build_sim_rejects_unknown_engine(tmp_path):
    ctx = _ctx(tmp_path)
    runner = Runner(ctx)
    with pytest.raises(RunError, match="unknown sim engine"):
        runner._build_sim(_mat(tmp_path), "blender", "flat_ground", None)


def test_build_sim_isaac_requires_launcher(tmp_path):
    # isaac_sim review needs an exported bundle + the desktop launcher; with a
    # bundle present it fails loud on the missing sim_launcher.
    py = tmp_path / "python.exe"
    py.write_text("", encoding="utf-8")
    run = _mat(tmp_path)
    bd = run.run_dir / "_export" / "b"
    bd.mkdir(parents=True)
    (bd / "deploy.json").write_text("{}", encoding="utf-8")
    (bd / "policy.onnx").write_bytes(b"x")
    ctx = _ctx(tmp_path, cfg={"installs": {"isaac_lab": {"python": str(py)}}})
    runner = Runner(ctx)
    with pytest.raises(RunError, match="sim_launcher"):
        runner._build_sim(run, "isaac_sim", "flat_ground", None)


def test_build_sim_mujoco_uses_shipped_launcher(tmp_path, monkeypatch):
    # mujoco review needs no user launcher — it runs the shipped sim_review.py in
    # a mujoco+onnx interpreter against the exported bundle.
    from unitport import finalizeshim as _fs

    py = tmp_path / "python.exe"; py.write_text("", encoding="utf-8")
    run = _mat(tmp_path)
    bd = run.run_dir / "_export" / "b"
    bd.mkdir(parents=True)
    (bd / "deploy.json").write_text("{}", encoding="utf-8")
    (bd / "policy.onnx").write_bytes(b"x")
    monkeypatch.setattr(_fs, "find_viewer_python", lambda cfg: (str(py), None))
    ctx = _ctx(tmp_path)
    runner = Runner(ctx)
    cmd, kw = runner._build_sim(run, "mujoco", "flat_ground", None)
    assert cmd[0] == str(py)
    assert any(str(c).endswith("sim_review.py") for c in cmd)
    assert "--bundle" in cmd and str(bd) in cmd


def test_resolve_sim_policy_fails_loud_without_checkpoint(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    ctx = _ctx(tmp_path, cfg={"workspace": {"dir": str(ws)}})
    runner = Runner(ctx)
    with pytest.raises(RunError, match="no model_.*checkpoint"):
        runner._resolve_sim_policy(None)


def test_resolve_sim_policy_picks_latest_by_mtime(tmp_path):
    import os
    import time

    ws = tmp_path / "ws"
    (ws / "runA").mkdir(parents=True)
    (ws / "runB").mkdir(parents=True)
    older = ws / "runA" / "model_900.pt"   # higher iteration but OLDER file
    newer = ws / "runB" / "model_100.pt"
    older.write_bytes(b"a")
    newer.write_bytes(b"b")
    now = time.time()
    os.utime(older, (now - 100, now - 100))
    os.utime(newer, (now, now))
    ctx = _ctx(tmp_path, cfg={"workspace": {"dir": str(ws)}})
    runner = Runner(ctx)
    assert runner._resolve_sim_policy(None) == newer


def test_resolve_sim_policy_ref_containment(tmp_path):
    from unitport.errors import SecurityError

    ws = tmp_path / "ws"
    ws.mkdir()
    outside = tmp_path / "outside" / "model_1.pt"
    outside.parent.mkdir()
    outside.write_bytes(b"x")
    ctx = _ctx(tmp_path, cfg={"workspace": {"dir": str(ws)}})
    runner = Runner(ctx)
    # an explicit ref escaping workspace + registered roots is rejected loud
    with pytest.raises(SecurityError):
        runner._resolve_sim_policy(str(outside))
    # inside the workspace it resolves
    inside = ws / "model_2.pt"
    inside.write_bytes(b"y")
    assert runner._resolve_sim_policy(str(inside)) == inside.resolve()


def test_gate_allows_sync_runs():
    env = protocol.make_req(Verb.SYNC_RUNS, id="1")
    assert protocol.assert_inbound_allowed(env) == Verb.SYNC_RUNS


def test_sync_runs_lists_persisted_runs_and_filters(tmp_path):
    import json

    ws = tmp_path / "ws"
    base = ws / "training" / "runs" / "isaac_lab"

    def mk(run_id, project, owner="uid-1", status="completed", extra=None):
        d = base / run_id
        d.mkdir(parents=True)
        data = {
            "run_id": run_id, "backend": "isaac_lab", "owner_uid": owner,
            "canvas_project": project, "status": status,
            "materialized_at": "2026-07-17T00:00:00Z",
            "started_at": f"2026-07-17T0{mk.n}:00:00Z",
        }
        data.update(extra or {})
        (d / "run.json").write_text(json.dumps(data), encoding="utf-8")
        mk.n += 1
        return d

    mk.n = 0
    mk("run-a", "projA")
    d_b = mk("run-b", "projB", extra={"iteration": 40, "total": 100, "status": "running"})
    mk("run-x", "projB", owner="uid-OTHER")   # different account → never listed
    (d_b / "results.json").write_text(json.dumps({"run_id": "run-b", "manifest": {"id": "sku1", "block": "bundles"}}), encoding="utf-8")
    (d_b / "metrics.jsonl").write_text(
        '{"kind":"progress","iteration":40,"total":100,"ts":"t"}\n'
        '{"kind":"metric","metric":{"Mean reward":1.5},"ts":"t"}\n',
        encoding="utf-8",
    )

    ctx = _ctx(tmp_path, cfg={"workspace": {"dir": str(ws)}})
    ctx.paired_uid = "uid-1"

    env = protocol.make_req(Verb.SYNC_RUNS, id="1", payload={"project": "projB", "include_metrics": True})
    res = _run_async(verbs.handle_inbound(ctx, env))
    runs = res["payload"]["runs"]
    assert [r["run_id"] for r in runs] == ["run-b"]           # projA + other-account excluded
    r = runs[0]
    assert r["status"] == "stale"                              # says running, no live handle → honest
    assert r["active"] is False
    assert r["iteration"] == 40 and r["total"] == 100
    assert r["results"]["manifest"]["id"] == "sku1"
    assert [e["kind"] for e in r["metrics"]] == ["progress", "metric"]

    # no project filter → both own runs, newest started_at first
    env2 = protocol.make_req(Verb.SYNC_RUNS, id="2", payload={})
    runs2 = _run_async(verbs.handle_inbound(ctx, env2))["payload"]["runs"]
    assert [r["run_id"] for r in runs2] == ["run-b", "run-a"]


def test_metrics_tail_caps(tmp_path):
    from unitport import results as _results

    d = tmp_path / "run"
    d.mkdir()
    lines = "".join('{"kind":"metric","metric":{"m":%d}}\n' % i for i in range(50))
    (d / "metrics.jsonl").write_text(lines, encoding="utf-8")
    tail = _results.read_metrics_tail(d, 10)
    assert len(tail) == 10
    assert tail[-1]["metric"]["m"] == 49


def test_log_tail_reads_and_bounds(tmp_path):
    from unitport import results as _results

    d = tmp_path / "run"
    d.mkdir()
    assert _results.read_log_tail(d) == ""   # no file → empty, not an error
    (d / "train.log").write_text("line one\nline two\nline three\n", encoding="utf-8")
    assert "line three" in _results.read_log_tail(d)
    # oversized: only the trailing max_bytes come back, first partial line dropped
    big = "".join("row %04d filler filler filler\n" % i for i in range(4000))
    (d / "train.log").write_text(big, encoding="utf-8")
    tail = _results.read_log_tail(d, max_bytes=2000)
    assert len(tail.encode("utf-8")) <= 2000
    assert "row 3999" in tail


def test_collect_results_honors_export_name(tmp_path):
    from unitport import results as _results

    d = tmp_path / "run"
    d.mkdir()
    (d / "model_10.pt").write_bytes(b"x")
    # named export → manifest.name is the user's name, NOT "<run_id> checkpoint"
    out = _results.collect_results("run-123", d, {"bundle_name": "Go2 Flat Walk", "robot_sku": "unitree_go2"})
    assert out["manifest"]["name"] == "Go2 Flat Walk"
    # <NEW> sentinel / absent → falls back to the run-id name
    out2 = _results.collect_results("run-123", d, {"bundle_name": "<NEW>"})
    assert out2["manifest"]["name"] == "run-123 checkpoint"
    out3 = _results.collect_results("run-123", d, {})
    assert out3["manifest"]["name"] == "run-123 checkpoint"


def test_sync_runs_includes_log_tail(tmp_path):
    import json

    ws = tmp_path / "ws"
    d = ws / "training" / "runs" / "isaac_lab" / "run-z"
    d.mkdir(parents=True)
    (d / "run.json").write_text(json.dumps({
        "run_id": "run-z", "backend": "isaac_lab", "owner_uid": "uid-1",
        "status": "completed", "started_at": "2026-07-17T00:00:00Z",
    }), encoding="utf-8")
    (d / "train.log").write_text("boot\nLearning iteration 1/10\ndone\n", encoding="utf-8")
    ctx = _ctx(tmp_path, cfg={"workspace": {"dir": str(ws)}})
    ctx.paired_uid = "uid-1"
    env = protocol.make_req(Verb.SYNC_RUNS, id="1", payload={"include_metrics": True})
    res = _run_async(verbs.handle_inbound(ctx, env))
    assert "done" in res["payload"]["runs"][0]["log"]


def test_build_policy_results_maps_manifest_and_inlines_files(tmp_path):
    from unitport import finalize as _finalize

    bd = tmp_path / "bundle"
    bd.mkdir()
    (bd / "policy.onnx").write_bytes(b"\x08\x08onnxbytes")
    (bd / "manifest.yaml").write_text("name: go2\n", encoding="utf-8")
    report = {
        "bundle_dir": str(bd),
        "manifest_path": str(bd / "manifest.yaml"),
        "policy_path": str(bd / "policy.onnx"),
        "files": ["policy.onnx", "manifest.yaml"],
        "is_amp": False,
        "fields": {
            "name": "go2 flat", "version": "v1", "policy_format": "onnx",
            "policy_file": "policy.onnx", "obs_dim": 45, "action_dim": 12,
            "action_type": "joint_position", "control_frequency_hz": 50.0,
            "decimation": 4, "robot_sku": "b1f3e435aabe", "algorithm": "PPO",
            "deploy_contract_version": 2, "joint_names": ["hip_FL", "hip_FR"],
            "inference_convention": "isaac_lab", "joint_array_format": "USD",
            "sim2sim": "clean", "amp_source": None, "normalization": False,
        },
    }
    out = _finalize.build_policy_results(report, run_id="run-1", backend="isaac_lab")
    assert out["bundle_kind"] == "policy"
    man = out["manifest"]
    assert man["block"] == "bundles" and man["schema"] == "unitport.resource/bundles@1"
    p = man["payload"]
    assert p["bundle_kind"] == "policy"
    assert p["robot_sku"] == "b1f3e435aabe"
    assert p["obs_dim"] == 45 and p["action_dim"] == 12 and p["decimation"] == 4
    assert p["policy_format"] == "onnx" and p["algorithm"] == "ppo"
    assert p["backend"] == "isaac_lab"
    # files are inlined as base64 for the browser to upload
    names = {f["name"]: f for f in out["files"]}
    assert "policy.onnx" in names and names["policy.onnx"].get("b64")
    # body_ref file name is present; uri filled in by the browser after upload
    assert man["body_refs"][0]["file"] == "policy.onnx"
    assert man["checksum"] and man["checksum"].startswith("sha256:")


def test_finalize_policy_bundle_refuses_retired_backend(tmp_path):
    """A run dir written by an older helper can still be adopted from disk, so
    the finalizer must refuse it — and say RETIRED, not just "not IsaacLab"."""
    from unitport import finalize as _finalize
    from unitport.bundle import MaterializedRun
    from unitport.errors import RunError

    run = MaterializedRun("r1", "sb3_mujoco", tmp_path, tmp_path / "training_spec.json", {})
    with pytest.raises(RunError, match="retired"):
        _finalize.finalize_policy_bundle(run, cfg={})


def test_stop_sim_reports_not_running(tmp_path):
    ctx = _ctx(tmp_path)
    env = protocol.make_req(Verb.STOP_SIM, id="1", run_id="r-none", payload={})
    res = _run_async(verbs.handle_inbound(ctx, env))
    assert res["payload"]["ok"] is True
    assert res["payload"]["stopped"] is False


def _mat(tmp_path):
    from unitport.bundle import MaterializedRun

    run_dir = tmp_path / "run"
    run_dir.mkdir(exist_ok=True)
    cfg_file = run_dir / "unitport_env_cfg.py"
    if not cfg_file.exists():
        cfg_file.write_text("# cfg\n", encoding="utf-8")
    return MaterializedRun("r1", "isaac_lab", run_dir, cfg_file, {})
