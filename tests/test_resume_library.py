# -*- coding: utf-8 -*-
"""Guard: a resume seed from the user's LIBRARY is staged verified, and stays scratch.

The end-to-end claim (compile → signed URL → an argv naming the measured file)
lives in `backend/tests/test_checkpoint_resume_argv.py`. This file owns the
helper-side units, and each one asserts a consequence rather than "no raise":
the file the launcher will open, the bytes in it, and which checkpoint the
workspace's scanners would pick.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from unitport import lanes, results, startpoint
from unitport.bundle import MaterializedRun
from unitport.errors import RunError
from unitport.runner import Runner

LIB = "storage://user-data/u1/web/resource/bundles/b1/model_1999.pt"
SEED = b"RSL-RL-CHECKPOINT-1999" * 16


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _served(tmp_path: Path, body: bytes = SEED) -> str:
    p = tmp_path / "served.pt"
    p.write_bytes(body)
    return p.resolve().as_uri()


def _resume(tmp_path: Path, **over):
    r = {"ref": LIB, "load_mode": "warm_start_actor",
         "object": "resource/bundles/b1/model_1999.pt", "name": "model_1999.pt",
         "sha256": _sha(SEED), "bytes": len(SEED), "url": _served(tmp_path)}
    r.update(over)
    return r


def test_the_library_shape_is_recognised_and_nothing_else(tmp_path):
    assert startpoint.is_library(LIB)
    for bad in ("storage://resource/bundles/b1", LIB.replace(".pt", ".onnx"),
                LIB.replace(".pt", "Xpt"), LIB.replace("/b1/", "/b1/x/"),
                "run:run-1", "helper:///x/model_1.pt"):
        assert not startpoint.is_library(bad), bad


def test_a_library_seed_lands_in_scratch_with_the_measured_bytes(tmp_path):
    run_dir = tmp_path / "run"
    pt = startpoint.stage_library(_resume(tmp_path), run_dir=run_dir)
    assert pt == run_dir / lanes.CKPT_DIR / "model_1999.pt"
    assert _sha(pt.read_bytes()) == _sha(SEED)


@pytest.mark.parametrize("over, why", [
    ({"url": ""}, "download link"),
    ({"sha256": ""}, "checksum"),
    ({"sha256": "0" * 64}, "does not match"),
])
def test_a_seed_that_cannot_be_verified_is_refused_and_not_left(tmp_path, over, why):
    run_dir = tmp_path / "run"
    with pytest.raises(RunError, match=why):
        startpoint.stage_library(_resume(tmp_path, **over), run_dir=run_dir)
    d = run_dir / lanes.CKPT_DIR
    assert not (d.exists() and list(d.glob("*.pt*"))), list(d.glob("*"))


def test_launch_args_takes_a_library_seed_on_the_local_lane(tmp_path):
    run_dir = tmp_path / "training" / "runs" / "isaac_lab" / "run-1"
    run = MaterializedRun("run-1", "isaac_lab", run_dir, run_dir / "cfg.py",
                          {"launch": {"args": ["--load_run", "{{CKPT_DIR}}",
                                               "--checkpoint", "{{CKPT_FILE}}"],
                                      "resume": _resume(tmp_path)}})
    r = Runner(type("Ctx", (), {"cfg": {"workspace": {"dir": str(tmp_path)},
                                        "resource": {"roots": []}},
                                "emit": staticmethod(lambda *a, **k: None)})())
    argv = r._launch_args(run, str(run_dir).replace("\\", "/"), lane=lanes.LANE_LOCAL)
    opened = Path(argv[argv.index("--load_run") + 1]) / argv[argv.index("--checkpoint") + 1]
    assert opened.is_file() and _sha(opened.read_bytes()) == _sha(SEED)


def test_a_library_seed_is_refused_by_a_lane_that_does_not_declare_it(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    run = MaterializedRun("run-1", "isaac_lab", run_dir, run_dir / "cfg.py",
                          {"launch": {"args": ["--load_run", "{{CKPT_DIR}}",
                                               "--checkpoint", "{{CKPT_FILE}}"],
                                      "resume": _resume(tmp_path)}})
    monkeypatch.setitem(lanes.FILLS, lanes.LANE_LOCAL,
                        tuple(x for x in lanes.FILLS[lanes.LANE_LOCAL] if x != "checkpoint_storage"))
    r = Runner(type("Ctx", (), {"cfg": {"workspace": {"dir": str(tmp_path)}},
                                "emit": staticmethod(lambda *a, **k: None)})())
    with pytest.raises(RunError, match="library"):
        r._launch_args(run, "/w", lane=lanes.LANE_LOCAL)


def test_no_scanner_mistakes_a_staged_seed_for_this_runs_output(tmp_path):
    """The seed's iteration is HIGHER than the run's own, so any scanner that saw
    it would pick it. Three readers: the run's checkpoint list, a review's
    "has this run trained" gate, and sim2sim's workspace-wide default."""
    ws = tmp_path / "ws"
    run_dir = ws / "training" / "runs" / "isaac_lab" / "run-1"
    startpoint.stage_library(_resume(tmp_path), run_dir=run_dir)
    assert results.latest_checkpoint(run_dir) is None
    own = run_dir / "model_10.pt"
    own.write_bytes(b"trained")
    assert results.latest_checkpoint(run_dir) == own
    r = Runner(type("Ctx", (), {"cfg": {"workspace": {"dir": str(ws)}, "resource": {"roots": []}},
                                "emit": staticmethod(lambda *a, **k: None)})())
    # The seed is made NEWEST, so a newest-mtime pick that could see it would take
    # it. Set explicitly: a touch() can land in the same mtime tick as the write
    # before it, and a tie hands `max` whichever it met first.
    import os
    t = own.stat().st_mtime
    os.utime(run_dir / lanes.CKPT_DIR / "model_1999.pt", (t + 60, t + 60))
    assert r._resolve_sim_policy(None) == own
