"""In-process end-to-end: receive-bundle → materialize → start-run → telemetry →
push-results, driven against the mock trainer (no relay, no GPU). Proves the
LH-P4/P5/P6 plumbing deterministically."""

import sys
from pathlib import Path

import pytest

from unitport import bundle as bundlemod
from unitport import config as cfgmod
from unitport.verbs import HelperContext

MOCK = str(Path(__file__).parent / "mock_trainer.py")


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNITPORT_HOME", str(tmp_path))
    return tmp_path


def _make_bundle(uid, env_cfg_source, run_id="smoke-1"):
    # IsaacLab wire shape (the only one): the compiled artifact is env-cfg .py
    # source produced by the cloud compile (POST /api/export/env-cfg).
    return {
        "run_id": run_id,
        "backend": "isaac_lab",
        "provenance": {"owner_uid": uid},
        "env_cfg": {"source": env_cfg_source},
        "spec": {"max_iterations": 3},
        "assets": [],
    }


def test_receive_start_results(home, monkeypatch):
    cfgmod.save_token({"access_token": "x", "uid": "uid-test", "device_id": "d1"})
    cfgmod.set_engine_field("isaac_lab", "launcher", MOCK)
    cfgmod.set_engine_field("isaac_lab", "python", sys.executable)
    cfgmod.set_workspace(str(home / "ws"))
    # The policy finalizer is a separate stage with its own tests, and whether
    # it is "available" depends on what happens to be installed on the machine
    # running this suite. Pin it OFF so this test measures the training
    # plumbing only.
    from unitport import finalizeshim as _fs

    monkeypatch.setattr(_fs, "status", lambda cfg=None: {"available": False})

    ctx = HelperContext()
    events = []
    ctx.emit = events.append
    assert ctx.paired_uid == "uid-test"

    # 1) receive-bundle → materialize
    run = bundlemod.materialize(
        _make_bundle("uid-test", "# compiled env-cfg\n"), ctx.paired_uid, ctx.cfg
    )

    assert run.config_file.name == "unitport_env_cfg.py"
    assert run.config_file.read_text(encoding="utf-8") == "# compiled env-cfg\n"
    assert (run.run_dir / "spec.json").exists()
    assert (run.run_dir / "run.json").exists()
    ctx.runs[run.run_id] = {"run": run}
    import hashlib
    asset = home / "robot.usd"
    asset.write_bytes(b"#usda 1.0\n")
    run.spec["robot_usd"] = {"object": "resource/robot_assets/user/go2/robot.usd",
                             "url": asset.as_uri(), "name": asset.name,
                             "sha256": hashlib.sha256(asset.read_bytes()).hexdigest()}
    run.spec["launch"] = {"args": ["--log_dir", "{{LOG_DIR}}", "--max_iterations", "3",
                                     "--unitport_robot_usd", "{{ROBOT_USD}}"]}

    # 2) start-run → real subprocess (mock trainer) → 3) telemetry
    runner = ctx.get_runner()
    runner.start(run)
    runner.wait(run.run_id, timeout=30)

    tail = [e["payload"] for e in events if e.get("verb") == "tail-logs"]
    kinds = {p.get("kind") for p in tail}
    assert "progress" in kinds
    assert "cmdmetrics" in kinds
    assert "done_sentinel" in kinds
    # a progress frame carries iteration/total
    prog = [p for p in tail if p.get("kind") == "progress"]
    assert prog and prog[-1]["iteration"] == 3 and prog[-1]["total"] == 3

    # 4) push-results emitted with a checkpoint manifest
    pushes = [e for e in events if e.get("verb") == "push-results"]
    assert pushes, "no push-results emitted"
    payload = pushes[0]["payload"]
    assert Path(payload["checkpoint"]).exists()
    man = payload["manifest"]
    assert man["schema"] == "unitport.resource/bundles@1"
    assert man["payload"]["bundle_kind"] == "checkpoint"
    assert man["payload"]["checkpoint_ref"].startswith("helper://")
    assert man["payload"]["run_id"] == "smoke-1"
    assert len(man["id"]) == 12  # 12-hex SKU

    # run.json reflects completion
    import json

    rj = json.loads((run.run_dir / "run.json").read_text(encoding="utf-8"))
    assert rj["status"] == "completed"
    assert rj["returncode"] == 0


def test_exit_zero_without_the_loop_done_marker_is_failed(home, monkeypatch):
    """Kit's shutdown ends the trainer with status 0 even after an exception
    escaped it: a NaN traceback at iteration 34 was reported `completed`
    (2026-09-28). A trainer that never announced the end of its training loop
    did not finish, and no checkpoint of it is pushed as a result."""
    cfgmod.save_token({"access_token": "x", "uid": "uid-test", "device_id": "d1"})
    cfgmod.set_engine_field("isaac_lab", "launcher", MOCK)
    cfgmod.set_engine_field("isaac_lab", "python", sys.executable)
    cfgmod.set_workspace(str(home / "ws"))
    from unitport import finalizeshim as _fs

    monkeypatch.setattr(_fs, "status", lambda cfg=None: {"available": False})
    monkeypatch.setenv("MOCK_TRAINER_DIE_AT_EXIT_ZERO", "1")
    ctx = HelperContext()
    events = []
    ctx.emit = events.append
    run = bundlemod.materialize(
        _make_bundle("uid-test", "# compiled env-cfg\n", run_id="smoke-nan"), ctx.paired_uid, ctx.cfg
    )
    ctx.runs[run.run_id] = {"run": run}
    import hashlib
    asset = home / "robot.usd"
    asset.write_bytes(b"#usda 1.0\n")
    run.spec["robot_usd"] = {"object": "resource/robot_assets/user/go2/robot.usd",
                             "url": asset.as_uri(), "name": asset.name,
                             "sha256": hashlib.sha256(asset.read_bytes()).hexdigest()}
    run.spec["launch"] = {"args": ["--log_dir", "{{LOG_DIR}}", "--max_iterations", "3",
                                     "--unitport_robot_usd", "{{ROBOT_USD}}"]}
    runner = ctx.get_runner()
    runner.start(run)
    runner.wait(run.run_id, timeout=30)

    import json

    rj = json.loads((run.run_dir / "run.json").read_text(encoding="utf-8"))
    assert rj["status"] == "failed"
    assert not [e for e in events if e.get("verb") == "push-results"], (
        "a run that did not finish must not publish its checkpoint as the result"
    )
    lines = [e["payload"].get("line") or "" for e in events if e.get("verb") == "tail-logs"]
    assert any("never reported the loop done" in l for l in lines)
