"""The helper finalizes with the SHIPPED payload, on a clean-install box.

Before this, `finalizeshim.status()` ANDed three desktop-only probes — a src
tree containing `application/` + `registers/` (last hop: the literal
`A:/111/UnitPort/src`), an interpreter carrying torch AND mujoco (preferring
`A:/111/UnitPort/.venv311/...`), and a user_config_dir holding
`registers/robots_custom.json`. On a machine that only ran
`pip install -U unitport` all three are None, so training finished, the
checkpoint landed, and NO policy bundle was ever produced — one log line, hours
after dispatch, naming three things that do not exist on that machine.

`helper` is the FIRST entry in the default fallback order, so that is where a
never-run canvas goes.

These are wiring assertions. The ARTIFACT — a bundle file on disk, produced by
this module's own `_FINALIZE_SCRIPT` — is measured in
`backend/tests/test_payload_finalize_artifact.py`, which executes the shipped
bridge rather than a re-implementation of it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unitport import config as cfgmod  # noqa: E402
from unitport import finalizeshim  # noqa: E402
from unitport.errors import RunError  # noqa: E402


@pytest.fixture()
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNITPORT_HOME", str(tmp_path))
    monkeypatch.delenv("UNITPORT_DESKTOP_SRC", raising=False)
    cfgmod.load_config.cache_clear() if hasattr(cfgmod.load_config, "cache_clear") else None
    return tmp_path


def _stub_probe(monkeypatch, packages):
    """Make every discovered interpreter report `packages`."""
    from unitport import capabilities as caps
    monkeypatch.setattr(caps, "probe_python",
                        lambda p, *a, **k: {"python": str(p), "packages": dict(packages)})
    monkeypatch.setattr(caps, "discover_pythons", lambda cfg: [])


def test_status_is_available_with_nothing_but_an_isaac_interpreter(home, monkeypatch):
    """(a) The headline claim, as a measurement rather than a grep.

    No desktop tree, no UNITPORT_DESKTOP_SRC, no user_config_dir — just the
    interpreter that trained the run. And NO value in the result may mention the
    author's own checkout.
    """
    _stub_probe(monkeypatch, {"torch": "2.0", "onnxruntime": "1.17", "yaml": "6.0"})
    cfg = {"installs": {"isaac_lab": {"python": str(home / "isaac" / "python.exe")}}}
    st = finalizeshim.status(cfg)
    assert st["available"] is True, st
    assert st["finalize_python"], st
    assert st["payload_root"], st
    # The claim is that no DESKTOP-CHECKOUT path appears. Deliberately not "no
    # path containing UnitPort": payload_root legitimately lives inside the
    # installed wheel, which on a dev box sits under the repo checkout.
    blob = json.dumps(st).replace("\\\\", "/")
    for dead in ("UnitPort/src", ".venv311", "robots_custom.json"):
        assert dead not in blob, (dead, blob)
    assert blob.count("remote_payload") == 1, blob


def test_status_names_the_missing_package(home, monkeypatch):
    """A refusal that cannot say WHICH package is missing is unactionable."""
    _stub_probe(monkeypatch, {"torch": "2.0", "onnxruntime": None, "yaml": "6.0"})
    cfg = {"installs": {"isaac_lab": {"python": str(home / "isaac" / "python.exe")}}}
    st = finalizeshim.status(cfg)
    assert st["available"] is False
    assert "onnxruntime" in (st["reason"] or ""), st


def test_mujoco_is_not_required_for_finalize(home, monkeypatch):
    """Measured licence (artifact test A8): with the compile service's
    precomputed PD stash the whole finalize completes with mujoco blocked. A
    predicate that still demanded it would take a working machine out of
    service for a package the stash-hit path never touches."""
    _stub_probe(monkeypatch, {"torch": "2.0", "onnxruntime": "1.17", "yaml": "6.0",
                              "mujoco": None})
    cfg = {"installs": {"isaac_lab": {"python": str(home / "isaac" / "python.exe")}}}
    assert finalizeshim.status(cfg)["available"] is True


def test_the_viewer_probe_is_separate_and_does_want_mujoco(home, monkeypatch):
    """sim_review.py imports mujoco; finalize does not. One predicate for both
    jobs would refuse one machine for the other's missing package."""
    _stub_probe(monkeypatch, {"torch": "2.0", "onnxruntime": "1.17", "yaml": "6.0",
                              "mujoco": None, "numpy": "1.26"})
    cfg = {"installs": {"isaac_lab": {"python": str(home / "isaac" / "python.exe")}}}
    py, why = finalizeshim.find_viewer_python(cfg)
    assert py is None and "mujoco" in (why or ""), (py, why)


def test_a_run_without_training_spec_refuses_and_says_who_owed_it(home, monkeypatch):
    """(b) training_spec.json is the finalizer's ONLY spec source now.

    The payload carries `TrainingSpec.from_dict` and deliberately no compiler,
    so this interpreter cannot rebuild the spec from a canvas. The refusal must
    name the file and the compile service, and must NOT prescribe re-running
    training — the one action that cannot help against a server that will drop
    the field again.
    """
    _stub_probe(monkeypatch, {"torch": "2.0", "onnxruntime": "1.17", "yaml": "6.0"})
    run = home / "run"
    run.mkdir(parents=True)
    (run / "deploy_meta.json").write_text("{}", encoding="utf-8")
    cfg = {"installs": {"isaac_lab": {"python": str(home / "isaac" / "python.exe")}}}
    with pytest.raises(RunError) as exc:
        finalizeshim.finalize_run(run, bundle_name="x", cfg=cfg)
    msg = str(exc.value)
    assert "training_spec.json" in msg, msg
    assert "compile service" in msg, msg
    assert "canvas.v1.json" not in msg, msg


def test_the_child_gets_the_payload_and_that_runs_own_spec(home, monkeypatch):
    """(c) The spec actually REACHES the child.

    A status() that reports available while the bridge still recompiled from a
    canvas would pass the two tests above and ship the defect. This asserts the
    argv shape (a script FILE plus an args FILE — never a -c payload, which
    cmd.exe re-parses when the Isaac interpreter is a .bat) and the args'
    contents.
    """
    _stub_probe(monkeypatch, {"torch": "2.0", "onnxruntime": "1.17", "yaml": "6.0"})
    run = home / "run"
    run.mkdir(parents=True)
    (run / "deploy_meta.json").write_text("{}", encoding="utf-8")
    (run / "training_spec.json").write_text('{"algorithm": "PPO"}', encoding="utf-8")

    seen = {}

    class _P:
        returncode = 0
        stdout = "UNITPORT_FINALIZE_JSON:" + json.dumps({"bundle_dir": "b", "files": []})
        stderr = ""

    def _fake_run(args, **kw):
        seen["argv"] = list(args)
        seen["args_file"] = Path(args[-1]).read_text(encoding="utf-8")
        seen["script"] = Path(args[-2]).read_text(encoding="utf-8")
        return _P()

    monkeypatch.setattr(finalizeshim.subprocess, "run", _fake_run)
    cfg = {"installs": {"isaac_lab": {"python": str(home / "isaac" / "python.exe")}}}
    finalizeshim.finalize_run(run, bundle_name="x", cfg=cfg)

    argv = seen["argv"]
    assert "-c" not in argv, argv
    assert argv[-2].endswith(".py"), argv
    assert argv[-1].endswith(".json"), argv

    a = json.loads(seen["args_file"])
    from unitport import payload as _payload
    assert a["payload_root"] == str(_payload.local_dir()), a
    assert a["training_spec"] == str(run / "training_spec.json"), a
    assert a["run_dir"] == str(run), a

    # And the script it wrote is the SHIPPED constant, not something rebuilt.
    assert seen["script"] == finalizeshim._FINALIZE_SCRIPT
    assert "TrainingSpec.from_dict" in seen["script"]
    assert "canvas_to_ir" not in seen["script"], (
        "the bridge still recompiles from a canvas — the payload has no compiler")
