"""configure verb (browser-widget local-config surface, C11 extension).

Covers the allowlist gate, the enumerated action set, path validation (fail
loud on bad paths / unknown actions), and that mutations persist + flag change.
"""
import asyncio

import pytest

from unitport import config as cfgmod
from unitport import protocol, verbs
from unitport.errors import SecurityError, VerbError


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNITPORT_HOME", str(tmp_path))
    monkeypatch.delenv("UNITPORT_BASE_URL", raising=False)
    return tmp_path


def _ctx():
    return verbs.HelperContext(device_id="dev-test")


def test_configure_is_allowlisted_cloud_to_helper():
    env = {"v": 1, "kind": "req", "verb": "configure", "id": "x", "payload": {"action": "get"}}
    assert protocol.assert_inbound_allowed(env) == "configure"


def test_get_returns_snapshot(home):
    out = verbs._do_configure(_ctx(), "get", {})
    assert "config" in out and "compile" in out["config"] and "resource" in out["config"]


def test_doctor_returns_checks(home):
    out = verbs._do_configure(_ctx(), "doctor", {})
    assert isinstance(out["checks"], list) and out["checks"]
    assert {"status", "message"} <= set(out["checks"][0])


def test_add_root_validates_existence(home, tmp_path):
    real = tmp_path / "assets"
    real.mkdir()
    out = verbs._do_configure(_ctx(), "add-root", {"path": str(real)})
    assert out["_changed"] and str(real).replace("\\", "/") in out["config"]["resource"]["roots"]


def test_add_root_rejects_missing_path(home):
    with pytest.raises(VerbError):
        verbs._do_configure(_ctx(), "add-root", {"path": "A:/nope/does/not/exist"})


def test_set_engine_rejects_bad_field(home):
    with pytest.raises(VerbError):
        verbs._do_configure(_ctx(), "set-engine", {"engine": "isaac_lab", "field": "evil", "value": "x"})


def test_set_engine_rejects_missing_path(home):
    with pytest.raises(VerbError):
        verbs._do_configure(_ctx(), "set-engine", {"engine": "isaac_lab", "field": "python", "value": "A:/nope.exe"})


def test_set_engine_rejects_retired_backend(home):
    """SB3/MuJoCo is retired (D-P6): the browser widget still ships an SB3 tab,
    so the helper — not the page — has to be the thing that says no."""
    with pytest.raises(VerbError, match="invalid engine/field"):
        verbs._do_configure(
            _ctx(), "set-engine",
            {"engine": "sb3_mujoco", "field": "python", "value": "A:/py.exe"},
        )


def test_set_workspace_persists(home, tmp_path):
    ws = tmp_path / "projects" / "p1"
    ws.parent.mkdir(parents=True)  # parent must exist (validated); workspace itself created on run
    out = verbs._do_configure(_ctx(), "set-workspace", {"path": str(ws)})
    assert out["_changed"]
    assert cfgmod.load_config()["workspace"]["dir"] == str(ws).replace("\\", "/")


def test_unknown_action_fails_loud(home):
    with pytest.raises(VerbError):
        verbs._do_configure(_ctx(), "rm-rf", {"path": "/"})


def test_handle_configure_get_via_dispatch(home):
    ctx = _ctx()
    env = protocol.make_req("configure", "c1", {"action": "get"})
    res = asyncio.run(verbs.handle_inbound(ctx, env))
    assert res["kind"] == "res" and res["payload"]["ok"] and res["payload"]["action"] == "get"
