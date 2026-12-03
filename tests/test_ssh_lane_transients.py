# -*- coding: utf-8 -*-
"""The SSH lane's staged inputs: verified on arrival, invisible to the results,
gone at the end.

Every failure here is the same family as the AMP argv bug — the run FINISHES.
A truncated USD loads as a partial articulation; a seed checkpoint left in the
run dir makes a run that produced nothing report a policy; a `_ckpt` that is
never reaped leaves a few hundred MB per run on a machine the user rents by the
hour, forever, because nothing else would ever look there.

The criteria are deliberately NOT: "TRANSIENT_DIRS contains '_ckpt'" (green the
instant the constant is typed, and green even if no scanner reads it), "the
staged file exists" (says nothing about whether the trainer can open it), or
"container_verify_commands returns a non-empty list" (says nothing about whether
the line runs). Each one below asserts the CONSEQUENCE.
"""

import hashlib
from pathlib import Path

import pytest

from unitport import lanes, motions, results, robot_usd, ssh
from unitport.bundle import MaterializedRun
from unitport.errors import RemoteError
from unitport.runner import Runner


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _runner(cfg=None):
    ctx = type("Ctx", (), {"cfg": cfg or {"workspace": {"dir": "."},
                                          "resource": {"roots": []}},
                           "emit": staticmethod(lambda *a, **k: None)})()
    return Runner(ctx)


def _run(tmp_path, spec=None):
    d = tmp_path / "rundir"
    d.mkdir(parents=True, exist_ok=True)
    return MaterializedRun("run-1", "isaac_lab", d, d / "cfg.py", spec or {})


# ── the results side: a seed is not an output ───────────────────────────────
def test_a_seed_in_the_run_dir_is_not_this_runs_output(tmp_path):
    """The consequence, not the exclusion list. `collect_results` must still say
    the run produced nothing, which is what makes `_finish` record 'failed'
    instead of exporting a policy that is really the starting weights."""
    d = tmp_path / "rundir"
    (d / lanes.CKPT_DIR).mkdir(parents=True)
    (d / lanes.CKPT_DIR / "model_1500.pt").write_bytes(b"seed")
    assert results.find_checkpoints(d) == []
    assert results.latest_checkpoint(d) is None


def test_a_real_checkpoint_beside_a_seed_is_still_found(tmp_path):
    """The other direction: the exclusion must not swallow the run's own output.
    A test that only asserted the first half would pass a scanner that returned
    nothing at all."""
    d = tmp_path / "rundir"
    (d / lanes.CKPT_DIR).mkdir(parents=True)
    (d / lanes.CKPT_DIR / "model_1500.pt").write_bytes(b"seed")
    sub = d / "2026-09-02_10-00-00"
    sub.mkdir()
    (sub / "model_200.pt").write_bytes(b"real")
    got = [p.name for p in results.find_checkpoints(d)]
    assert got == ["model_200.pt"], got


def test_the_model_pull_leaves_the_scratch_on_the_remote(tmp_path, monkeypatch):
    """`_sftp_walk` walks the whole remote run dir. Without the exclusion the seed
    comes HOME and re-creates the contamination on the other side of the wire,
    where a local-side design choice cannot prevent it."""
    walked = ["/r/2026/model_200.pt", "/r/_ckpt/model_1500.pt",
              "/r/_motions/ab/walk.txt", "/r/_robot/robot.usd", "/r/params.pkl"]
    got = []

    class _Sftp:
        def get(self, remote, local):
            got.append(remote)
            Path(local).write_bytes(b"x")

        def close(self):
            pass

    monkeypatch.setattr(ssh, "_sftp_walk", lambda _s, _d: iter(walked))
    client = type("C", (), {"open_sftp": staticmethod(_Sftp)})()
    ssh.sftp_pull_models(client, "/r", tmp_path / "local")
    assert got == ["/r/2026/model_200.pt", "/r/params.pkl"], got


# ── the container side: the copy is checked, and the scratch is not returned ─
def test_the_container_check_is_a_sha256sum_of_the_manifest():
    """Asserting the list is non-empty would pass a line that checked nothing;
    the line's CONTENT is what aborts the run before Isaac boots."""
    shape = {"runtime": "docker", "container_name": "isaac"}
    lines = robot_usd.container_verify_commands(shape, "/work")
    assert len(lines) == 1
    assert motions.SUMS_FILE in lines[0]
    assert "sha256sum -c" in lines[0]
    assert robot_usd.ROBOT_DIR in lines[0]
    # a native remote has no second copy to check
    assert robot_usd.container_verify_commands({"runtime": "native"}, "/work") == []


def test_the_scratch_is_dropped_before_the_copy_back(tmp_path):
    """`_motions` (up to 2 GB) and `_payload` ALREADY round-tripped back over
    `docker cp` on every containerised run. `_ckpt` must never make that trip at
    all — the host run dir is where the checkpoint scanners look."""
    r = _runner()
    shape = {"runtime": "docker", "container_name": "isaac"}
    pre, post, _stop = r._docker_stage(shape, _run(tmp_path), "/remote/run")
    rm = [c for c in post if "rm -rf" in c]
    assert len(rm) == 1, post
    for d in lanes.TRANSIENT_DIRS:
        assert d in rm[0], (d, rm[0])
    # …and the copy-back still happens, after the sweep
    assert post.index(rm[0]) < max(i for i, c in enumerate(post) if "docker cp" in c)


def test_the_container_checks_are_opt_in_per_kind(tmp_path):
    r = _runner()
    shape = {"runtime": "docker", "container_name": "isaac"}
    plain, _p, _s = r._docker_stage(shape, _run(tmp_path), "/remote/run")
    both, _p, _s = r._docker_stage(shape, _run(tmp_path), "/remote/run",
                                   verify_robot=True, verify_ckpt=True)
    assert len(both) == len(plain) + 2, (plain, both)
    joined = " ".join(both)
    assert robot_usd.ROBOT_DIR in joined and lanes.CKPT_DIR in joined


# ── the disk precheck must count what will actually be sent ────────────────
def test_the_preflight_counts_the_usd_and_the_seed(tmp_path):
    """Counting only the clips understated the need by up to 2 GB of USD plus a
    multi-hundred-MB checkpoint, and `preflight_disk` is the only thing between
    that and a half-uploaded run on a full disk."""
    r = _runner()
    run = _run(tmp_path)
    usd = tmp_path / "robot.usd"
    usd.write_bytes(b"u" * 5000)
    pt = tmp_path / "model_1500.pt"
    pt.write_bytes(b"p" * 7000)
    assert r._staged_bytes(run, []) == 0
    r._usd_plans[run.run_id] = usd
    r._ckpt_plans[run.run_id] = (pt, pt.name, _sha(pt.read_bytes()))
    assert r._staged_bytes(run, []) == 12000


# ── the reaper deletes all four, and only when it is sure ──────────────────
def test_cleanup_remote_targets_every_transient(tmp_path):
    seen = []

    class _Box:
        def exec_command(self, cmd, timeout=None):
            seen.append(cmd)
            class _S:
                channel = None
                def recv_exit_status(self_inner):
                    return 0
                def read(self_inner):
                    return b""
            s = _S()
            s.channel = s
            return (None, s, s)

        def close(self):
            pass

    motions.cleanup_remote(_Box(), "/remote/run", shape={"runtime": "native"},
                           container_run_dir="/work")
    joined = " ".join(seen)
    for d in lanes.TRANSIENT_DIRS:
        assert "/remote/run/" + d in joined, (d, joined)


def test_the_usd_verifier_aborts_when_the_remote_cannot_hash(monkeypatch, tmp_path):
    """`remote_digests` returns an EMPTY hash when the host has no sha256 tool.
    Treating unverifiable as verified is how a truncated USD reaches Isaac."""
    usd = tmp_path / "robot.usd"
    usd.write_bytes(b"#usda 1.0\n")
    monkeypatch.setattr(motions, "remote_digests", lambda *a, **k: {})
    monkeypatch.setattr(ssh, "sftp_put_file", lambda *a, **k: None)
    with pytest.raises(Exception) as e:
        robot_usd.verify_and_repair(object(), "/remote/run/_robot", "robot.usd",
                                    _sha(usd.read_bytes()), usd)
    assert "could not hash" in str(e.value) or "verification" in str(e.value)


def test_the_usd_verifier_retransmits_once_then_accepts(monkeypatch, tmp_path):
    usd = tmp_path / "robot.usd"
    usd.write_bytes(b"#usda 1.0\n")
    want = _sha(usd.read_bytes())
    calls = {"n": 0}
    puts = []

    def _digests(_c, _d, names):
        calls["n"] += 1
        return {} if calls["n"] == 1 else {names[0]: want}

    monkeypatch.setattr(motions, "remote_digests", _digests)
    monkeypatch.setattr(ssh, "sftp_put_file", lambda *a, **k: puts.append(a))
    robot_usd.verify_and_repair(object(), "/remote/run/_robot", "robot.usd",
                                want, usd)
    assert len(puts) == 1, puts          # exactly one repair attempt, not a loop
