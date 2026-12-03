# -*- coding: utf-8 -*-
"""Guard: resume resolves on THIS machine, or refuses — never a silent scratch.

The wheel is the unit of release, so its own suite must fail if the resolver, the
leftover sweep or the capability declaration regresses, independently of the web
backend. The end-to-end claim (an argv naming a file that exists and byte-matches
the produced checkpoint) lives in `backend/tests/test_checkpoint_resume_argv.py`;
this file owns the helper-side units.

WHY THE FAILURE MODE IS THE POINT. The launcher only WARNS on an unresolvable
`--load_run` and then trains a fresh policy at exit 0
(`il_train_launcher.py`). So every refusal below is protecting against a
*silent two-hour wrong run*, not against a crash. MEASURED, and the reason
`_resume_args` refuses a scheme-bearing value rather than tolerating it:
`Path('helper://A:/ws/.../model_1500.pt').parent` is
`helper:\\A:\\ws\\...`, i.e. a plausible-looking directory that does not exist.

Ctx stub note: it MUST carry `emit`. The checkpoint branch calls `_emit_log`,
which calls `self.ctx.emit`; `test_amp_argv_guard.py`'s stub has only `cfg` and
would raise AttributeError — a harness crash rather than a failure.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from unitport import lanes, capabilities, startpoint
from unitport.bundle import MaterializedRun
from unitport.errors import RemoteError, RunError, SecurityError
from unitport.runner import Runner


def _ws(tmp_path: Path, rid: str = "run-1", backend: str = "isaac_lab"):
    d = tmp_path / "training" / "runs" / backend / rid / "checkpoints"
    d.mkdir(parents=True)
    (d / "model_500.pt").write_bytes(b"OLD")
    newest = d / "model_1500.pt"
    newest.write_bytes(b"NEW")
    return newest


def _cfg(tmp_path: Path, roots=None):
    return {"workspace": {"dir": str(tmp_path)},
            "resource": {"roots": list(roots or [])}}


def _runner(cfg):
    return Runner(type("Ctx", (), {
        "cfg": cfg, "emit": staticmethod(lambda *a, **k: None)})())


def _run(tmp_path, launch, rid="run-1", backend="isaac_lab"):
    run_dir = tmp_path / "training" / "runs" / backend / rid
    return MaterializedRun(rid, backend, run_dir, run_dir / "cfg.py",
                           {"launch": launch})


# ── startpoint.resolve: containment is the rule most likely to be wrong ────
def test_a_checkpoint_under_the_workspace_run_tree_resolves_with_no_roots(tmp_path):
    """THE case that would kill the feature if containment were copied from
    security.resolve_helper_uri: that resolver raises when no resource root is
    declared, and the run tree is not a registered root."""
    pt = _ws(tmp_path)
    got = startpoint.resolve("helper://" + pt.resolve().as_posix(),
                             cfg=_cfg(tmp_path), backend="isaac_lab")
    assert got == pt.resolve()


def test_a_checkpoint_under_a_registered_root_resolves(tmp_path):
    other = tmp_path / "elsewhere"
    other.mkdir()
    pt = other / "model_7.pt"
    pt.write_bytes(b"X")
    got = startpoint.resolve("helper://" + pt.resolve().as_posix(),
                             cfg=_cfg(tmp_path, [str(other)]), backend="isaac_lab")
    assert got == pt.resolve()


def test_a_checkpoint_outside_both_is_refused(tmp_path):
    other = tmp_path.parent / (tmp_path.name + "_outside")
    other.mkdir(exist_ok=True)
    pt = other / "model_7.pt"
    pt.write_bytes(b"X")
    with pytest.raises(SecurityError):
        startpoint.resolve("helper://" + pt.resolve().as_posix(),
                           cfg=_cfg(tmp_path), backend="isaac_lab")


def test_run_id_resolves_to_the_highest_iteration(tmp_path):
    _ws(tmp_path)
    got = startpoint.resolve("run:run-1", cfg=_cfg(tmp_path), backend="isaac_lab")
    assert got.name == "model_1500.pt"


def test_run_id_is_keyed_on_backend_and_id_not_a_wildcard(tmp_path):
    """Two runs may share an id across backends; a */* scan resolves the wrong
    one."""
    _ws(tmp_path, rid="shared", backend="isaac_lab")
    with pytest.raises(RunError):
        startpoint.resolve("run:shared", cfg=_cfg(tmp_path), backend="sb3_mujoco")


def test_storage_refs_are_refused_with_a_reason(tmp_path):
    with pytest.raises(RunError) as e:
        startpoint.resolve("storage://resource/bundles/abc",
                           cfg=_cfg(tmp_path), backend="isaac_lab")
    assert "storage" in str(e.value).lower()


def test_a_deployment_artifact_is_refused(tmp_path):
    pt = _ws(tmp_path)
    onnx = pt.parent / "policy.onnx"
    onnx.write_bytes(b"X")
    with pytest.raises(RunError) as e:
        startpoint.resolve("helper://" + onnx.resolve().as_posix(),
                           cfg=_cfg(tmp_path), backend="isaac_lab")
    assert "optimizer" in str(e.value)


def test_a_missing_file_is_refused(tmp_path):
    _ws(tmp_path)
    missing = (tmp_path / "training" / "runs" / "isaac_lab" / "run-1"
               / "checkpoints" / "model_9999.pt")
    with pytest.raises(RunError):
        startpoint.resolve("helper://" + missing.as_posix(),
                           cfg=_cfg(tmp_path), backend="isaac_lab")


# ── _launch_args: the substitution and the sweep ───────────────────────────
def _launch_with_ckpt(ref):
    return {"args": ["--task", "X", "--load_run", "{{CKPT_DIR}}",
                     "--checkpoint", "{{CKPT_FILE}}"],
            "resume": {"ref": ref, "load_mode": "resume"}}


def test_launch_args_fills_both_placeholders(tmp_path):
    pt = _ws(tmp_path)
    cfg = _cfg(tmp_path)
    argv = _runner(cfg)._launch_args(
        _run(tmp_path, _launch_with_ckpt("helper://" + pt.resolve().as_posix())),
        str(tmp_path).replace("\\", "/"), lane=lanes.LANE_LOCAL)
    assert "{{CKPT_DIR}}" not in argv and "{{CKPT_FILE}}" not in argv
    assert pt.name in argv


def test_launch_args_delivers_a_remote_resume(tmp_path):
    """INVERTED 2026-09-02, and the second half of the assertion is the point.

    The seed is staged to `<remote_run_dir>/_ckpt` and NOT copied into the local
    run dir. A `model_*.pt` inside a run dir is found by four scanners —
    `results.find_checkpoints`, `results.latest_checkpoint` (which feeds
    `startpoint.resolve`'s `run:` arm), `_resolve_review_bundle` and
    `_resolve_sim_policy`, the last of which picks the newest `model_*.pt`
    across the WHOLE workspace — so a locally staged seed would make somebody
    else's starting weights this workspace's sim2sim default."""
    pt = _ws(tmp_path)
    cfg = _cfg(tmp_path)
    run = _run(tmp_path, _launch_with_ckpt("helper://" + pt.resolve().as_posix()))
    r = _runner(cfg)
    argv = r._launch_args(run, "/remote/run", lane=lanes.LANE_SSH)
    assert argv[argv.index("--load_run") + 1] == "/remote/run/" + lanes.CKPT_DIR, argv
    assert argv[argv.index("--checkpoint") + 1] == pt.name, argv
    staged, name, sha = r._ckpt_plans[run.run_id]
    assert staged == pt, (staged, pt)          # the RESOLVED ORIGINAL, not a copy
    assert name == pt.name and len(sha) == 64
    assert not (run.run_dir / lanes.CKPT_DIR).exists()


def test_placeholders_without_a_descriptor_are_refused(tmp_path):
    _ws(tmp_path)
    cfg = _cfg(tmp_path)
    launch = {"args": ["--load_run", "{{CKPT_DIR}}", "--checkpoint", "{{CKPT_FILE}}"]}
    with pytest.raises(RunError) as e:
        _runner(cfg)._launch_args(_run(tmp_path, launch),
                                  str(tmp_path).replace("\\", "/"), lane=lanes.LANE_LOCAL)
    assert "disagree" in str(e.value) or "reference" in str(e.value)


def test_an_unknown_leftover_placeholder_is_refused(tmp_path):
    _ws(tmp_path)
    cfg = _cfg(tmp_path)
    launch = {"args": ["--task", "X", "--future", "{{FOO}}"]}
    with pytest.raises(RunError) as e:
        _runner(cfg)._launch_args(_run(tmp_path, launch),
                                  str(tmp_path).replace("\\", "/"), lane=lanes.LANE_LOCAL)
    assert "{{FOO}}" in str(e.value)


# ── both resume signals refuse the SSH path ───────────────────────────────
def test_build_remote_refuses_the_legacy_field(tmp_path):
    """The DOCUMENTED envelope field (bundle.py) with no web writer. Dropping
    this half of the OR deletes a live loud refusal."""
    cfg = _cfg(tmp_path)
    run = MaterializedRun("run-1", "isaac_lab", tmp_path, tmp_path / "c.py",
                          {"resume_checkpoint": "helper:///x/model_1.pt"})
    with pytest.raises(RemoteError) as e:
        _runner(cfg)._build_remote(run, {"target_id": "t1"}, "/remote/run", {})
    # ASSERT ON THE MESSAGE, not merely the type. _build_remote raises
    # RemoteError for unrelated reasons too ("remote python not known"), so a
    # bare pytest.raises(RemoteError) passes with the resume guard DELETED —
    # green by construction. Caught by mutation M6a/M6b reddening nothing.
    assert "resume" in str(e.value).lower()


def test_build_remote_no_longer_refuses_the_cloud_descriptor(tmp_path):
    """INVERTED 2026-09-02. `launch.resume` is what the cloud sends and it is now
    DELIVERED (the seed is uploaded to <remote_run_dir>/_ckpt), so this bundle
    must get no further than any other bundle does in this stub.

    DIFFERENTIAL, not an absence check: both bundles are pushed through the same
    call and the two messages must differ. Asserting only that the cloud
    descriptor's message lacks the word "resume" would stay green if the guard
    came back under a reworded sentence, and asserting nothing raises is
    impossible here (the stub has no probed remote python)."""
    cfg = _cfg(tmp_path)
    cloud = MaterializedRun("run-1", "isaac_lab", tmp_path, tmp_path / "c.py",
                            {"launch": {"resume": {"ref": "run:run-1",
                                                   "load_mode": "resume"}}})
    legacy = MaterializedRun("run-1", "isaac_lab", tmp_path, tmp_path / "c.py",
                             {"resume_checkpoint": "helper:///x/model_1.pt"})
    with pytest.raises(RemoteError) as e_cloud:
        _runner(cfg)._build_remote(cloud, {"target_id": "t1"}, "/remote/run", {})
    with pytest.raises(RemoteError) as e_legacy:
        _runner(cfg)._build_remote(legacy, {"target_id": "t1"}, "/remote/run", {})
    assert "resume" not in str(e_cloud.value).lower(), str(e_cloud.value)
    assert "resume_checkpoint" in str(e_legacy.value), str(e_legacy.value)
    assert str(e_cloud.value) != str(e_legacy.value)


def test_resume_args_refuses_a_scheme_bearing_value(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(RunError):
        _runner(cfg)._resume_args({"resume_checkpoint": "helper:///x/model_1.pt"})


# ── the capability declaration ────────────────────────────────────────────
def test_the_manifest_declares_it_can_fill_a_checkpoint():
    fills = (capabilities.build_manifest().get("launch") or {}).get("fills") or []
    assert "checkpoint" in fills
