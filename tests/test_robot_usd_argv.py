# The helper actually FILLS {{ROBOT_USD}} — the leg a composed assertion misses.
#
# WHY THIS FILE EXISTS SEPARATELY FROM `test_user_robot_usd_to_run.py`. That file
# proves the four path forms agree across two languages, and it derives the
# launcher path THE SAME WAY runner.py derives it. Which means: delete runner's
# substitution block entirely and that file stays green. The value flow it proves
# would be real and the product would still not work, because nothing would put
# the path into the argv.
#
# So this file executes `Runner._launch_args` and reads the argv that comes out.
# It is the answer to "if every assertion passed, could the product still not
# work?" for this item.
#
# Run: python -m pytest _local_helper/tests/test_robot_usd_argv.py -q

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from unitport import lanes, capabilities, robot_usd
from unitport.bundle import MaterializedRun
from unitport.errors import RunError
from unitport.runner import Runner

PH = robot_usd.PLACEHOLDER


def _cfg(tmp_path: Path):
    return {"workspace": {"dir": str(tmp_path)}, "resource": {"roots": []}}


def _runner(cfg):
    return Runner(type("Ctx", (), {
        "cfg": cfg, "emit": staticmethod(lambda *a, **k: None)})())


def _run(tmp_path, spec, rid="run-1", backend="isaac_lab"):
    run_dir = tmp_path / "training" / "runs" / backend / rid
    run_dir.mkdir(parents=True, exist_ok=True)
    return MaterializedRun(rid, backend, run_dir, run_dir / "cfg.py", spec)


def _served(tmp_path, body=b"#usda 1.0\n" + b"g" * 4096):
    """A file on disk, served over file:// — the transport is not the subject
    here, the substitution is."""
    p = tmp_path / "served.usd"
    p.write_bytes(body)
    return p, hashlib.sha256(body).hexdigest()


def _spec(tmp_path, *, sha=None, url=None, name="robot.usd"):
    src, digest = _served(tmp_path)
    ref = {"name": name, "sha256": sha if sha is not None else digest}
    ref["url"] = url if url is not None else src.resolve().as_uri()
    return {"launch": {"args": ["--task", "X", "--unitport_robot_usd", PH]},
            "robot_usd": ref}


# ── the substitution itself ────────────────────────────────────────────────
def test_the_launcher_receives_a_real_path_not_the_placeholder(tmp_path):
    """THE assertion this whole item turns on: what reaches the trainer's argv."""
    run = _run(tmp_path, _spec(tmp_path))
    work = str(tmp_path / "wd").replace("\\", "/")
    argv = _runner(_cfg(tmp_path))._launch_args(run, work, lane=lanes.LANE_LOCAL)

    assert PH not in argv, "the placeholder survived into the argv"
    assert "--unitport_robot_usd" in argv
    got = argv[argv.index("--unitport_robot_usd") + 1]
    # The path is under the WORK dir (the in-container mount when containerised),
    # not under the run dir on this filesystem, and not the compile container's
    # temp path.
    assert got == work.rstrip("/") + "/" + robot_usd.ROBOT_DIR + "/robot.usd", got


def test_the_file_is_actually_on_disk_where_the_argv_says(tmp_path):
    """An argv pointing at nothing is the same outage with a nicer log line.

    The expected disk path is derived FROM THE ARGV, not from `ROBOT_DIR`.
    Reading the constant on both sides would make this assertion true no matter
    what it held -- and would go green even if the runner composed one directory
    name while `stage()` wrote to another, which is the exact disagreement worth
    catching."""
    run = _run(tmp_path, _spec(tmp_path))
    work = str(tmp_path / "wd").replace("\\", "/")
    argv = _runner(_cfg(tmp_path))._launch_args(run, work, lane=lanes.LANE_LOCAL)
    told = argv[argv.index("--unitport_robot_usd") + 1]
    assert told.startswith(work + "/"), (told, work)
    staged = run.run_dir / told[len(work) + 1:]
    assert staged.is_file() and staged.stat().st_size > 0, (
        "the argv names %s but nothing was staged there" % told)


def test_a_canvas_with_no_usd_is_untouched(tmp_path):
    """The five built-ins emit no placeholder, so this leg must be inert for
    them — including when no `robot_usd` block exists at all."""
    run = _run(tmp_path, {"launch": {"args": ["--task", "X"]}})
    with pytest.raises(RunError, match="verified robot USD"):
        _runner(_cfg(tmp_path))._preflight(run)
    assert not (run.run_dir / robot_usd.ROBOT_DIR).exists()


# ── the refusals, each for its own reason ──────────────────────────────────
def test_a_placeholder_with_no_reference_is_refused(tmp_path):
    """Substituting nothing hands a literal `{{ROBOT_USD}}` to a launcher whose
    argparse accepts it as a path."""
    run = _run(tmp_path, {"launch": {"args": ["--unitport_robot_usd", PH]}})
    with pytest.raises(RunError) as e:
        _runner(_cfg(tmp_path))._launch_args(
            run, str(tmp_path).replace("\\", "/"), lane=lanes.LANE_LOCAL)
    assert "no reference" in str(e.value)


def test_a_digest_mismatch_refuses(tmp_path):
    run = _run(tmp_path, _spec(tmp_path, sha="0" * 64))
    with pytest.raises(RunError) as e:
        _runner(_cfg(tmp_path))._launch_args(
            run, str(tmp_path).replace("\\", "/"), lane=lanes.LANE_LOCAL)
    assert "does not match" in str(e.value)


def test_the_remote_lane_delivers_it(tmp_path):
    """INVERTED 2026-09-02. This used to assert `_launch_args` REFUSED the SSH
    lane by name, which was true and was the defect: `capabilities.launch.fills`
    advertised `robot_usd` at the same time, so the Run dialog offered a custom
    server for a canvas the helper would then refuse — after the user had chosen
    it. The transport was already there (the run dir rides `sftp_put_dir` and
    then `docker cp`), so nothing had to be invented to make the declaration
    true; the refusal was the only thing in the way.

    Asserts the ARGV, because that is what the trainer reads, and the stash,
    because `start_remote` is what verifies the file after it lands."""
    run = _run(tmp_path, _spec(tmp_path))
    r = _runner(_cfg(tmp_path))
    argv = r._launch_args(run, "/remote/run", lane=lanes.LANE_SSH)
    i = argv.index("--unitport_robot_usd")
    assert argv[i + 1] == "/remote/run/" + robot_usd.ROBOT_DIR + "/robot.usd", argv
    assert PH not in argv
    # staged locally so the run-dir upload carries it, and stashed so the one
    # place with a live SSH session can size-check and verify it
    assert (run.run_dir / robot_usd.ROBOT_DIR / "robot.usd").is_file()
    assert run.run_id in r._usd_plans


def test_a_second_call_does_not_redownload(tmp_path):
    """A reattach or a retry must not pull hundreds of megabytes again. Measured
    by mtime, not by trusting the branch."""
    run = _run(tmp_path, _spec(tmp_path))
    r = _runner(_cfg(tmp_path))
    work = str(tmp_path / "wd").replace("\\", "/")
    r._launch_args(run, work, lane=lanes.LANE_LOCAL)
    staged = run.run_dir / robot_usd.ROBOT_DIR / "robot.usd"
    first = staged.stat().st_mtime_ns
    r._launch_args(run, work, lane=lanes.LANE_LOCAL)
    assert staged.stat().st_mtime_ns == first


# ── the capability the page gates on ───────────────────────────────────────
def test_the_manifest_declares_it_can_fill_this(tmp_path):
    """The page refuses BEFORE dispatch on this key's absence. If the daemon can
    fill the placeholder and does not say so, every Run on a generated robot is
    refused with 'your helper is too old' — the feature shipped and turned
    itself off."""
    fills = (capabilities.build_manifest(_cfg(tmp_path))
             .get("launch", {}).get("fills", []))
    assert "robot_usd" in fills, fills
    assert "robot_mjcf" not in fills
    manifest = capabilities.build_manifest(_cfg(tmp_path))
    advertised = manifest["launch"]["fills_by_lane"]
    assert set(advertised) == set(lanes.FILLS)
    for lane, names in advertised.items():
        assert "robot_usd" in names, lane
        assert "robot_mjcf" not in names, lane
    # And the four it already had are still there: adding a capability must not
    # drop one, which would silently disable checkpoints or AMP.
    for k in ("config", "log_dir", "motions", "checkpoint"):
        assert k in fills, (k, fills)
