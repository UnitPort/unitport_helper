# -*- coding: utf-8 -*-
"""Guard: an AMP canvas must not train as plain PPO.

WHY THIS FILE EXISTS (read before deleting an xfail)
----------------------------------------------------
Measured 2026-08-09 on a real Isaac install, with the exact argv the helper
builds for a spec carrying ``algorithm=AMP_PPO`` and a real compiled AMP
env-cfg::

    exit=0
    [UnitPort][AMP][RSI][WARN] pool 'default' not registered - skipping RSI ...
    Training time: 4.54 seconds
    [UnitPort] TRAINING_LOOP_DONE

No ``[UnitPort] AMP_PPO runner active`` anywhere. The launcher's
``--unitport_algorithm`` argparse default is ``"PPO"`` and the AMP branch is
gated on ``== "AMP_PPO"``, so an AMP canvas trains to completion as plain PPO:
exit 0, normal duration, plausible-looking metrics.

The failure class is therefore **"silently produces a normal-looking wrong
result"**, not "raises". That kind of defect comes back in another shape unless
a guard outlives the fix, so this test is written BEFORE the fix and marked
xfail(strict=True): the suite stays honest today, and the moment the fix lands
the strict xfail turns into a failure that says "flip me to a real assertion".

The env-cfg half of AMP compiles correctly (the RSI event term is emitted from
the same canvas) — only the launcher half was never wired. Two halves of one
config, neither validating the other. That asymmetry is the structural cause,
and it is what the second guard (launcher-side cross-check) has to close.
"""

from pathlib import Path

import pytest

from unitport.bundle import MaterializedRun
from unitport.runner import Runner

AMP_SPEC = {
    "algorithm": "AMP_PPO",
    "robot_sku": "go2",
    "robot_family": "quadruped",
    "max_iterations": 100,
    "seed": 1,
    "amp": {
        "amp_reward_coef": 0.5,
        "task_reward_lerp": 0.6,
        "disc_grad_penalty": 10.0,
        "amp_replay_buffer_size": 1000000,
    },
}

ISAAC_CFG = {
    "installs": {
        "isaac_lab": {
            "python": "C:/isaac/venv/Scripts/python.exe",
            "launcher": "C:/isaac/launcher/il_train_launcher.py",
            "isaac_lab_path": "C:/isaac/IsaacLab",
        }
    }
}


# What the cloud assembles and puts in the bundle (compile_config -> launch).
CLOUD_LAUNCH = {
    "args": ["--task", "UnitPort-Custom-v0", "--unitport_config", "{{CONFIG}}",
             "--log_dir", "{{LOG_DIR}}", "--headless",
             "--unitport_algorithm", "AMP_PPO",
             "--unitport_amp_obs_fields",
             "joint_pos,toe_pos_local,base_lin_vel_local,base_ang_vel_local,joint_vel,root_height",
             "--unitport_amp_reward_coef", "0.5"],
    "motion_refs": [],
}


def _amp_run(tmp_path):
    spec = dict(AMP_SPEC)
    spec["launch"] = CLOUD_LAUNCH
    return MaterializedRun("run-amp", "isaac_lab", tmp_path,
                           tmp_path / "unitport_env_cfg.py", spec)


def _runner(cfg):
    return Runner(type("Ctx", (), {"cfg": cfg})())


def _argv_local(tmp_path):
    r = _runner(ISAAC_CFG)
    if not Path(ISAAC_CFG["installs"]["isaac_lab"]["python"]).exists():
        pytest.skip("no local Isaac install on this machine")
    cmd, _kw = r._build_isaac(_amp_run(tmp_path))
    return cmd


def _flag_value(argv, flag):
    return argv[argv.index(flag) + 1] if flag in argv and argv.index(flag) + 1 < len(argv) else None


# --- the guard, on both dispatch paths ---------------------------------------
def test_local_dispatch_carries_the_amp_algorithm_flag(tmp_path):
    argv = _argv_local(tmp_path)
    assert "--unitport_algorithm" in argv, (
        "spec says AMP_PPO but the argv omits --unitport_algorithm; the launcher "
        "defaults to PPO and trains the wrong thing with exit 0"
    )
    assert _flag_value(argv, "--unitport_algorithm") == "AMP_PPO"


def test_local_dispatch_carries_a_non_empty_obs_field_list(tmp_path):
    """Empty is not good enough: the launcher exits 4 on an empty list, and for
    manipulator/wheeled/generic the registry template is intentionally empty —
    those must fail at assembly time with a clear message, not at Isaac boot."""
    argv = _argv_local(tmp_path)
    fields = _flag_value(argv, "--unitport_amp_obs_fields")
    assert fields, "--unitport_amp_obs_fields missing or empty"
    assert len([f for f in fields.split(",") if f.strip()]) >= 3


def test_remote_dispatch_carries_the_amp_algorithm_flag():
    spec = dict(AMP_SPEC); spec["launch"] = CLOUD_LAUNCH
    cmd, *_ = _runner({})._build_isaac_remote(
        MaterializedRun("run-amp", "isaac_lab", Path("/local/run"),
                        Path("/local/run/unitport_env_cfg.py"), spec),
        {"python": "/usr/bin/python3"}, "/remote/runs/run-amp", {"runtime": "native"})
    assert "--unitport_algorithm AMP_PPO" in cmd or "'AMP_PPO'" in cmd
    assert "{{" not in cmd, cmd
    assert "/remote/runs/run-amp/unitport_env_cfg.py" in cmd


def test_remote_amp_never_dispatches_a_clip_it_could_not_deliver(tmp_path):
    """Motion delivery has its own suite (test_motion_delivery.py). What belongs
    HERE is the invariant it shares with this file: when a clip cannot be
    delivered, the run must not start. Dropping it would leave a valid-looking
    AMP command with a smaller expert pool — trains to completion, wrong result,
    no error. The specific failure below is a clip the page could not sign."""
    from unitport.errors import RunError

    spec = dict(AMP_SPEC)
    spec["launch"] = {"args": CLOUD_LAUNCH["args"] + ["--unitport_amp_motion_files", "{{MOTIONS}}"],
                      "motion_refs": [{"uri": "storage://user-data/u/web/resource/motions/a/walk.npy"}]}
    with pytest.raises(RunError, match="download URL"):
        _runner({})._build_isaac_remote(
            MaterializedRun("run-amp", "isaac_lab", tmp_path,
                            tmp_path / "unitport_env_cfg.py", spec),
            {"python": "/usr/bin/python3"}, "/remote/runs/run-amp", {"runtime": "native"})


# --- what is true TODAY, pinned so the regression is visible, not folklore ----
def test_placeholders_are_substituted_not_shipped_literally(tmp_path):
    """The cloud emits {{CONFIG}}/{{LOG_DIR}} because it cannot know the training
    machine's filesystem. Shipping them unsubstituted would hand the launcher a
    path that does not exist."""
    argv = _argv_local(tmp_path)
    assert not [a for a in argv if "{{" in a], argv
    assert _flag_value(argv, "--unitport_config").endswith("unitport_env_cfg.py")


def test_a_bundle_without_cloud_args_still_dispatches(tmp_path):
    """Older bundles carry no `launch` block; they must keep working (plain PPO
    path), not crash."""
    run = MaterializedRun("run-ppo", "isaac_lab", tmp_path,
                          tmp_path / "unitport_env_cfg.py", {"robot_sku": "go2"})
    if not Path(ISAAC_CFG["installs"]["isaac_lab"]["python"]).exists():
        pytest.skip("no local Isaac install on this machine")
    cmd, _ = _runner(ISAAC_CFG)._build_isaac(run)
    assert "--task" in cmd and "--unitport_algorithm" not in cmd
