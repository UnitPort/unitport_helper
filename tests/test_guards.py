# -*- coding: utf-8 -*-
"""The two guards against "normal-looking wrong result" failures.

Both subjects are pure functions on purpose — see unitport/guards.py. These
tests are the executable form of the rules; the prose in the design docs is the
explanation, not the enforcement.
"""

import pytest

from unitport.guards import (
    LIVENESS_ALIVE,
    LIVENESS_DEAD,
    LIVENESS_UNKNOWN,
    check_amp_consistency,
    should_reap,
)

# A compiled AMP env-cfg carries the RSI event term + AMP obs group; a PPO one
# carries neither. Trimmed to the markers the guard actually reads.
AMP_ENV_CFG = """
from isaaclab.utils import configclass
@configclass
class EventCfg:
    reset_base = EventTerm(func=mdp.reset_from_reference_motion, mode="reset")
@configclass
class ObservationsCfg:
    amp_obs: AmpObsCfg = AmpObsCfg()
"""
PPO_ENV_CFG = """
from isaaclab.utils import configclass
@configclass
class EventCfg:
    reset_base = EventTerm(func=mdp.reset_root_state_uniform, mode="reset")
"""

BASE_ARGV = ["--task", "UnitPort-Custom-v0", "--unitport_config", "/x/cfg.py",
             "--log_dir", "/x", "--headless"]


# --- guard 1: AMP halves must agree ------------------------------------------
def test_amp_env_cfg_with_ppo_argv_is_refused():
    """THE regression. Measured on hardware: this combination trains plain PPO to
    completion with exit 0 and no error."""
    v = check_amp_consistency(AMP_ENV_CFG, BASE_ARGV)
    assert not v
    assert v.code == "amp_env_cfg_but_ppo_argv"
    assert "exit 0" in v.message, "the message must name the failure mode, not just say invalid"
    assert any("reset_from_reference_motion" in e for e in v.evidence)


def test_amp_env_cfg_with_amp_argv_and_fields_passes():
    v = check_amp_consistency(AMP_ENV_CFG, BASE_ARGV + [
        "--unitport_algorithm", "AMP_PPO",
        "--unitport_amp_obs_fields", "joint_pos,joint_vel,root_height"])
    assert v, v.message


def test_amp_argv_with_empty_obs_fields_is_refused_before_dispatch():
    """The launcher exits 4 on this — but only after booting Isaac on a remote
    box. It is knowable here, for free."""
    for fields in ("", ",", " , "):
        v = check_amp_consistency(AMP_ENV_CFG, BASE_ARGV + [
            "--unitport_algorithm", "AMP_PPO", "--unitport_amp_obs_fields", fields])
        assert not v and v.code == "amp_obs_fields_empty", fields


def test_amp_argv_missing_obs_fields_entirely_is_refused():
    v = check_amp_consistency(AMP_ENV_CFG, BASE_ARGV + ["--unitport_algorithm", "AMP_PPO"])
    assert not v and v.code == "amp_obs_fields_empty"


def test_a_plain_ppo_run_is_not_disturbed():
    assert check_amp_consistency(PPO_ENV_CFG, BASE_ARGV)


def test_equals_form_of_the_flag_is_understood():
    """`--flag=value` must not read as "flag absent" — that would let an AMP run
    through the first check and then trip the second for the wrong reason."""
    v = check_amp_consistency(AMP_ENV_CFG, BASE_ARGV + [
        "--unitport_algorithm=AMP_PPO", "--unitport_amp_obs_fields=joint_pos,joint_vel"])
    assert v, v.message


def test_the_guard_is_pure():
    """No IO, no context: the point is that the launcher and the desktop runner
    can adopt it by COPYING, not by reimplementing."""
    import inspect

    from unitport import guards

    src = inspect.getsource(guards.check_amp_consistency)
    for forbidden in ("open(", "Path(", "subprocess", "requests", "os.environ", "self."):
        assert forbidden not in src, forbidden


# --- guard 2: orphan cleanup is fail-closed ----------------------------------
DAY = 86400.0


def test_a_live_session_is_never_reaped():
    assert not should_reap(LIVENESS_ALIVE, age_seconds=99 * DAY)


def test_an_unknown_liveness_result_is_never_reaped():
    """B4-b. SSH blip / tmux missing / timeout must not read as "it is gone"."""
    v = should_reap(LIVENESS_UNKNOWN, age_seconds=99 * DAY)
    assert not v
    assert v.code == "liveness_unknown"


@pytest.mark.parametrize("bogus", ["", "ERROR", "timeout", "no such session?", None])
def test_any_non_dead_answer_is_treated_as_unknown(bogus):
    """Fail-closed means the DEAD sentinel is the only thing that authorises a
    delete — not "anything that isn't ALIVE"."""
    assert not should_reap(bogus, age_seconds=99 * DAY)


def test_age_alone_never_authorises_deletion():
    """RL training running past 24h is normal, not evidence of death."""
    assert not should_reap(LIVENESS_UNKNOWN, age_seconds=365 * DAY)
    assert not should_reap(LIVENESS_ALIVE, age_seconds=365 * DAY)


def test_dead_and_old_is_the_only_reapable_combination():
    assert should_reap(LIVENESS_DEAD, age_seconds=2 * DAY)
    assert not should_reap(LIVENESS_DEAD, age_seconds=60), "dead but fresh: leave it"


def test_a_probe_timeout_does_not_delete_anything():
    """B4-b, exercised the way it will actually happen: the probe raises/times
    out, the caller maps that to UNKNOWN, and nothing is removed."""
    reaped = []

    def probe(run_id):
        raise TimeoutError("ssh: command timed out after 10s")

    for run_id in ("run-a", "run-b"):
        try:
            liveness = probe(run_id)
        except Exception:
            liveness = LIVENESS_UNKNOWN          # what the caller must do
        if should_reap(liveness, age_seconds=30 * DAY):
            reaped.append(run_id)

    assert reaped == [], "a timing-out probe deleted data — the exact fail-open bug"


# --- the guard is actually WIRED into dispatch, not merely available ---------
def test_dispatch_refuses_an_amp_canvas_sent_as_ppo(tmp_path):
    """Availability is not enforcement. This drives the real dispatch-side entry
    (`Runner._guard_amp`) with a real env-cfg file on disk."""
    from unitport.bundle import MaterializedRun
    from unitport.errors import RunError
    from unitport.runner import Runner

    cfg_file = tmp_path / "unitport_env_cfg.py"
    cfg_file.write_text(AMP_ENV_CFG, encoding="utf-8")
    run = MaterializedRun("r1", "isaac_lab", tmp_path, cfg_file, {"algorithm": "AMP_PPO"})
    r = Runner(type("Ctx", (), {"cfg": {}})())

    with pytest.raises(RunError) as exc:
        r._guard_amp(run, ["--task", "UnitPort-Custom-v0", "--headless"])
    assert "amp_env_cfg_but_ppo_argv" in str(exc.value)

    # ...and lets the correctly-assembled one through
    r._guard_amp(run, ["--task", "x", "--unitport_algorithm", "AMP_PPO",
                       "--unitport_amp_obs_fields", "joint_pos,joint_vel,root_height"])


def test_dispatch_refuses_when_the_compiled_config_cannot_be_read(tmp_path):
    """Not fail-open: if we cannot read the config we cannot judge it, and the
    trainer needs that exact file a moment later anyway."""
    from unitport.bundle import MaterializedRun
    from unitport.errors import RunError
    from unitport.runner import Runner

    run = MaterializedRun("r1", "isaac_lab", tmp_path, tmp_path / "missing.py", {})
    with pytest.raises(RunError, match="cannot read the compiled config"):
        Runner(type("Ctx", (), {"cfg": {}})())._guard_amp(run, ["--task", "x"])
