"""The policy export's prerequisites must survive the dispatch (2026-08-10).

`canvas.v1.json` (the finalizer's spec source), `deploy_meta.json` (the
DeployContract's PD/velocity source) and `training_spec.json` (the
`TrainingSpec.to_dict()` the training machine cannot rebuild for itself) are
COMPILE outputs, not run inputs.
Training never reads any of them, so losing them costs nothing until the very
end — when a finished, paid-for run turns out to have no exportable policy.

That is exactly what happened: the local-compile path dropped both files in the
run dir as a side effect of compiling there, the cloud precompile answered with
the env-cfg alone, and every web run since produced a checkpoint and no policy
bundle. The user found out by picking a two-month-old bundle out of an undated
library and watching it collapse.

So: they ride in the bundle, they land on disk, and finalize refuses to start
without them with a message that names who was supposed to send them.
"""

from pathlib import Path

import pytest

from unitport import bundle as bundlemod
from unitport import config as cfgmod
from unitport import finalizeshim
from unitport.errors import RunError, VerbError


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNITPORT_HOME", str(tmp_path))
    cfgmod.set_workspace(str(tmp_path / "ws"))
    return tmp_path


def _il_bundle(**extra):
    b = {
        "run_id": "r-export",
        "backend": "isaac_lab",
        "provenance": {"owner_uid": "me"},
        "spec": {"bundle_name": "my-policy"},
        "assets": [],
        "env_cfg": {"source": "# cfg\n"},
    }
    b.update(extra)
    return b


def test_the_export_prerequisites_land_in_the_run_dir(home):
    run = bundlemod.materialize(
        _il_bundle(canvas_v1={"version": "1.0.0", "nodes": []}, deploy_meta={"pd_param": {"wn": 1.0}}),
        paired_uid="me",
        cfg=cfgmod.load_config(),
    )
    assert (run.run_dir / "canvas.v1.json").is_file(), "canvas.v1.json was not written"
    assert (run.run_dir / "deploy_meta.json").is_file(), "deploy_meta.json was not written"
    import json

    assert json.loads((run.run_dir / "canvas.v1.json").read_text(encoding="utf-8"))["version"] == "1.0.0"
    assert json.loads((run.run_dir / "deploy_meta.json").read_text(encoding="utf-8"))["pd_param"]["wn"] == 1.0


def test_a_bundle_without_them_still_materializes(home):
    """Training must not be blocked by an export prerequisite — the run is still
    worth producing, and the checkpoint is still worth having. The refusal
    belongs at finalize time, where it can be acted on."""
    run = bundlemod.materialize(_il_bundle(), paired_uid="me", cfg=cfgmod.load_config())
    assert run.config_file.is_file()
    assert not (run.run_dir / "canvas.v1.json").exists()


def test_the_training_spec_lands_in_the_run_dir(home):
    """The third prerequisite. The training machine ships `TrainingSpec.from_dict`
    but NOT the compiler that builds one, so the spec the finalizer exports with
    can only come from the cloud, through the bundle, onto this disk."""
    import json

    run = bundlemod.materialize(
        _il_bundle(
            canvas_v1={"version": "1.0.0", "nodes": []},
            deploy_meta={"pd_param": {"wn": 1.0}},
            training_spec={"algorithm": "AMP_PPO", "max_iterations": 42, "seed": 7},
        ),
        paired_uid="me",
        cfg=cfgmod.load_config(),
    )
    p = run.run_dir / "training_spec.json"
    assert p.is_file(), "training_spec.json was not written — the finalizer has no spec to export with"
    got = json.loads(p.read_text(encoding="utf-8"))
    assert got["algorithm"] == "AMP_PPO", got
    assert got["max_iterations"] == 42 and got["seed"] == 7, got


def test_a_bundle_without_a_training_spec_still_materializes(home):
    """The deploy-order trap (server_agent_design.md §10.20). The page ships on
    git push; the compile Worker is a manual `wrangler deploy`. For that window
    a bundle arrives carrying the two older prerequisites and no training_spec —
    and that must still train. A hard refusal here would brick dispatch for
    every user until the service caught up, which is strictly worse than a run
    whose export fails at the end and says why."""
    run = bundlemod.materialize(
        _il_bundle(canvas_v1={"version": "1.0.0", "nodes": []}, deploy_meta={"pd_param": {"wn": 1.0}}),
        paired_uid="me",
        cfg=cfgmod.load_config(),
    )
    assert run.config_file.is_file()
    assert (run.run_dir / "canvas.v1.json").is_file()
    assert (run.run_dir / "deploy_meta.json").is_file()
    assert not (run.run_dir / "training_spec.json").exists()


def test_a_training_spec_that_cannot_be_written_fails_the_dispatch_now(home):
    """NOT best-effort, exactly like the other two: a write error surfaces at
    materialize time, where the dispatch can still be refused, instead of two
    hours later as a missing artifact."""
    cfg = cfgmod.load_config()
    # a DIRECTORY sitting where the file has to go — the write cannot succeed
    (bundlemod.run_root(cfg, "isaac_lab", "r-export") / "training_spec.json").mkdir(parents=True)
    with pytest.raises(VerbError) as exc:
        bundlemod.materialize(
            _il_bundle(training_spec={"algorithm": "PPO"}), paired_uid="me", cfg=cfg
        )
    assert "training_spec.json" in str(exc.value), exc.value


def test_finalize_names_the_missing_training_spec_and_who_owed_it(home, monkeypatch):
    """The spec source is training_spec.json, and the refusal must name it.

    REPLACES test_finalize_names_the_missing_canvas_and_who_owed_it, whose real
    assertion lived behind `if "canvas" in msg:` — after the canvas gate was
    replaced that branch could never run, leaving a test that asserted only the
    absence of one phrase. A guard that cannot fire is the class this whole item
    is about, so it is deleted rather than left looking present.
    """
    run = bundlemod.materialize(_il_bundle(), paired_uid="me", cfg=cfgmod.load_config())
    # Past the interpreter probe: the gate under test sits after it.
    monkeypatch.setattr(finalizeshim, "find_finalize_python", lambda cfg: ("python", None))
    with pytest.raises(RunError) as exc:
        finalizeshim.finalize_run(run.run_dir, bundle_name="x", cfg=cfgmod.load_config())
    msg = str(exc.value)
    assert "training_spec.json" in msg, msg
    assert "compile service" in msg, msg
    # Never prescribe the one action that cannot help against a server that
    # will drop the file again.
    assert "re-run training" not in msg.replace(
        "re-running training will not change that", ""), msg
    assert "canvas.v1.json" not in msg, msg


def test_finalize_names_the_missing_deploy_meta(home, monkeypatch):
    run = bundlemod.materialize(
        _il_bundle(training_spec={"algorithm": "PPO"}), paired_uid="me",
        cfg=cfgmod.load_config()
    )
    # Past the interpreter probe: the point of this test is the deploy_meta
    # gate, which sits after it. There is no desktop-src probe any more, and no
    # user_config_dir in the predicate — the payload reads neither.
    monkeypatch.setattr(finalizeshim, "find_finalize_python", lambda cfg: ("python", None))
    with pytest.raises(RunError) as exc:
        finalizeshim.finalize_run(run.run_dir, bundle_name="x", cfg=cfgmod.load_config())
    msg = str(exc.value)
    assert "deploy_meta.json" in msg, msg
    assert "obs_dim" not in msg, "the cryptic downstream symptom must not be the message"




def test_unitport_finalize_persists_what_the_browser_reads(home, monkeypatch, capsys):
    """`unitport finalize` is the manual repair for a run whose export failed.
    It rebuilt the bundle on disk and stopped there — but the browser learns
    about an exported policy ONLY by reading policy_results.json back out of the
    run dir on the next sync-runs, so the repair stayed invisible."""
    import json

    from unitport import cli
    from unitport import finalize as _finalize
    from unitport import finalizeshim as _fs

    run_dir = home / "runs" / "run-x"
    run_dir.mkdir(parents=True)
    (run_dir / "spec.json").write_text(json.dumps({"bundle_name": "from-the-export-node"}), encoding="utf-8")
    bundle_dir = run_dir / "_export" / "b"
    bundle_dir.mkdir(parents=True)
    (bundle_dir / "policy.onnx").write_bytes(b"onnx")

    seen = {}

    def fake_finalize_run(rd, *, bundle_name, version="v1", overwrite=True, cfg=None, **kw):
        seen["name"] = bundle_name
        return {"bundle_dir": str(bundle_dir), "manifest_path": str(bundle_dir / "manifest.yaml"),
                "policy_path": str(bundle_dir / "policy.onnx"), "files": ["policy.onnx"],
                "is_amp": False, "fields": {"name": bundle_name, "policy_file": "policy.onnx"}}

    monkeypatch.setattr(_fs, "status", lambda cfg: {"available": True,
                                                "payload_root": "p",
                                                "finalize_python": "python",
                                                "reason": None})
    monkeypatch.setattr(_fs, "finalize_run", fake_finalize_run)

    class _Args:
        run_dir = None
        name = None
        version = "v1"

    a = _Args(); a.run_dir = str(run_dir)
    rc = cli.cmd_finalize(a) if hasattr(cli, "cmd_finalize") else cli._cmd_finalize(a)
    assert rc == 0, capsys.readouterr()

    # the run's own Export-node name wins over the run-id fallback
    assert seen["name"] == "from-the-export-node", seen

    pr = run_dir / "policy_results.json"
    assert pr.is_file(), "policy_results.json not written — the canvas will never see this bundle"
    payload = json.loads(pr.read_text(encoding="utf-8"))
    assert payload["manifest"]["name"] == "from-the-export-node"
    assert payload["run_id"] == "run-x"
    # and it must be the SAME shape sync-runs ships / the canvas registers
    assert payload["manifest"]["block"] == "bundles"
    assert payload["manifest"]["payload"]["bundle_kind"] == "policy"
    assert any(f.get("b64") for f in payload["files"]), "small files must be inlined for upload"
    del _finalize  # imported for the reader's benefit: build_policy_results is what shapes the above


def test_the_export_outcome_is_persisted_not_just_emitted(home, monkeypatch):
    """The export result is the LAST thing a run says, which makes it the line
    nobody is watching for: a 2 h training ends, the tab is closed, and
    _emit_log writes to nobody. The reattach pane restores the trainer's own
    log, which never contained it — so the run looked like it produced no
    bundle at all."""
    import json

    from unitport import finalize as _finalize
    from unitport import finalizeshim as _fs
    from unitport import protocol, results, runner as runnermod

    run = bundlemod.materialize(_il_bundle(), paired_uid="me", cfg=cfgmod.load_config())

    emitted = []

    class _Ctx:
        cfg = cfgmod.load_config()
        paired_uid = "me"

        def emit(self, ev):
            emitted.append(ev)

    r = runnermod.Runner.__new__(runnermod.Runner)
    r.ctx = _Ctx()

    monkeypatch.setattr(_fs, "status", lambda cfg: {"available": True})
    monkeypatch.setattr(_finalize, "finalize_policy_bundle", lambda run, cfg=None: {
        "run_id": run.run_id, "files": [{"name": "policy.onnx"}],
        "manifest": {"name": "my-policy", "provenance": {"origin_uri": "/w/_export/my-policy"}},
    })
    r._finalize_policy(run)

    events = [json.loads(l) for l in (run.run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l]
    exp = [e for e in events if e.get("kind") == "export"]
    assert exp, "the export outcome was not persisted — a closed tab loses it forever"
    assert exp[0]["ok"] is True
    assert exp[0]["name"] == "my-policy"
    assert "my-policy" in exp[0]["line"] and "/w/_export/my-policy" in exp[0]["line"], exp[0]["line"]

    # and sync-runs must actually hand it back
    tail = results.read_metrics_tail(run.run_dir)
    assert any(e.get("kind") == "export" for e in tail), tail

    # the live path still emits it too
    assert any((e.get("payload") or {}).get("kind") == "export" for e in emitted), emitted


def test_a_failed_export_is_persisted_as_a_failure(home, monkeypatch):
    import json

    from unitport import finalize as _finalize
    from unitport import finalizeshim as _fs
    from unitport import runner as runnermod
    from unitport.errors import RunError as _RE

    run = bundlemod.materialize(_il_bundle(), paired_uid="me", cfg=cfgmod.load_config())

    class _Ctx:
        cfg = cfgmod.load_config()

        def emit(self, ev):
            pass

    r = runnermod.Runner.__new__(runnermod.Runner)
    r.ctx = _Ctx()
    monkeypatch.setattr(_fs, "status", lambda cfg: {"available": True})

    def boom(run, cfg=None):
        raise _RE("no v1 canvas")

    monkeypatch.setattr(_finalize, "finalize_policy_bundle", boom)
    r._finalize_policy(run)

    events = [json.loads(l) for l in (run.run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if l]
    exp = [e for e in events if e.get("kind") == "export"]
    assert exp and exp[0]["ok"] is False and "no v1 canvas" in exp[0]["line"], exp


def test_ordinary_telemetry_still_drops_the_raw_line(home):
    """Only the export event keeps `line`. The chart replay does not need the
    text, and the trainer's own log is persisted separately."""
    from unitport import runner as runnermod

    run = bundlemod.materialize(_il_bundle(), paired_uid="me", cfg=cfgmod.load_config())
    r = runnermod.Runner.__new__(runnermod.Runner)
    r._persist_metric(run, {"kind": "metric", "metric": {"reward": 1.0}, "line": "raw"})
    import json

    ev = json.loads((run.run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert "line" not in ev, ev
