# -*- coding: utf-8 -*-
"""A run this machine cannot honour is refused BEFORE anything starts.

Two facts were stamped into every bundle and read by nobody: the physics engine
the run was compiled for, and the Isaac Lab version its emitted configuration is
written against. Both only ever surfaced as a failure minutes into the run --
an ImportError after the GPU was already busy, or worse, a policy trained by a
different engine than the one the bundle claims, which exits 0.

These tests drive `Runner._preflight` directly rather than a whole launch,
because what is being asserted is the REFUSAL and its wording; a test that had
to start Isaac Lab could not run anywhere.
"""
from __future__ import annotations

import pytest

from unitport.errors import RunError
from unitport.runner import Runner


class _Spec(dict):
    pass


class _Run:
    def __init__(self, spec):
        self.run_id = "r-preflight"
        self.backend = "isaac_lab"
        self.spec = spec
        if spec:
            self.spec.setdefault("robot_usd", {"object": "resource/robot_assets/user/go2/robot.usdz"})
            self.spec.setdefault("launch", {"args": ["--unitport_robot_usd", "{{ROBOT_USD}}"]})


def _runner(monkeypatch, *, measured=None, declared=""):
    """``measured`` = the generation `detect_isaac_lab` read from the installed
    isaaclab (IT-D11); ``declared`` = ``installs.isaac_lab.target`` in the config."""
    r = Runner.__new__(Runner)
    r._emit_stage = lambda *a, **k: None          # type: ignore[attr-defined]
    import unitport.capabilities as caps
    import unitport.config as cfg

    monkeypatch.setattr(
        cfg, "load_config",
        lambda: {"installs": {"isaac_lab": ({"target": declared} if declared else {})}})
    monkeypatch.setattr(caps, "detect_isaac_lab", lambda c: {"generation": measured})
    return r


def test_a_bundle_from_before_the_gate_is_not_refused(monkeypatch):
    """Absence is not a mismatch. A dispatch that carries neither value predates
    the gate, and refusing it would make the gate impossible to adopt."""
    with pytest.raises(RunError, match="verified robot USD"):
        _runner(monkeypatch)._preflight(_Run(_Spec({})))


def test_a_matching_generation_passes(monkeypatch):
    _runner(monkeypatch, measured="il3")._preflight(
        _Run(_Spec({"solver": "newton", "isaac_lab_target": "il3"})))
    _runner(monkeypatch, measured="il2")._preflight(
        _Run(_Spec({"solver": "physx", "isaac_lab_target": "il2"})))


def test_an_unmeasured_local_generation_is_reported_not_refused(monkeypatch):
    """The machine did not report which Isaac Lab it has. That is an unknown, and
    an unknown is not a disagreement -- but it must be SAID, or 'not checked'
    and 'checked and fine' become the same silence."""
    said = []
    r = _runner(monkeypatch)
    r._emit_stage = lambda rid, stage, msg, pct: said.append(msg)  # type: ignore
    r._preflight(_Run(_Spec({"solver": "newton", "isaac_lab_target": "il3"})))
    assert said, "an unverified generation passed silently"
    assert "NOT" in said[0] and "verified" in said[0]
    assert "unitport doctor" in said[0], (
        "the note does not say how to make it verifiable: " + said[0])


def test_a_generation_mismatch_is_refused_and_names_both(monkeypatch):
    r = _runner(monkeypatch, measured="il2")
    with pytest.raises(RunError) as e:
        r._preflight(_Run(_Spec({"solver": "physx", "isaac_lab_target": "il3"})))
    msg = str(e.value)
    assert "2.3" in msg and "3.0" in msg, (
        "a refusal that names only one of the two generations leaves the operator "
        "guessing which end to change: " + msg)


def test_the_measurement_wins_over_the_declaration(monkeypatch):
    _runner(monkeypatch, measured="il3", declared="il2")._preflight(
        _Run(_Spec({"solver": "newton", "isaac_lab_target": "il3"})))


def test_newton_is_refused_on_isaac_lab_2(monkeypatch):
    """IT-D8: 2.3 has PhysX alone."""
    with pytest.raises(RunError):
        _runner(monkeypatch, measured="il2")._preflight(
            _Run(_Spec({"solver": "newton", "isaac_lab_target": "il2"})))


def test_an_unknown_engine_is_refused(monkeypatch):
    """Not a fallback. A bundle naming an engine this platform does not know is
    a version skew between the page and the node, and starting it anyway trains
    something nobody described."""
    r = _runner(monkeypatch, measured="il3")
    with pytest.raises(RunError):
        r._preflight(_Run(_Spec({"solver": "bullet", "isaac_lab_target": "il3"})))


@pytest.mark.parametrize("spec", [
    {"launch": {"args": ["--unitport_robot_usd", "{{ROBOT_USD}}"]}},
    {"robot_usd": {"object": "resource/robot_assets/user/go2/robot.usdz"}},
    {"robot_model": {"entry": "robot.xml"}, "robot_usd": {"object": "robot.usdz"},
     "launch": {"args": ["--unitport_robot_usd", "{{ROBOT_USD}}"]}},
])
def test_training_refuses_unprepared_assets_before_engine_checks(monkeypatch, spec):
    run = _Run({})
    run.spec = spec
    with pytest.raises(RunError, match="verified robot USD|Training-time MJCF"):
        _runner(monkeypatch)._preflight(run)
