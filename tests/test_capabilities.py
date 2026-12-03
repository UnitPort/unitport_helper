import pytest

from unitport import CAPABILITIES_SCHEMA
from unitport import capabilities as caps


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNITPORT_HOME", str(tmp_path))
    return tmp_path


def test_manifest_shape(home):
    m = caps.build_manifest()
    assert m["schema"] == CAPABILITIES_SCHEMA
    assert m["host"]["os"] in ("windows", "linux", "darwin", "unknown")
    assert set(m["engines"]) == {"isaac_lab", "mujoco"}
    for eng in m["engines"].values():
        assert "installed" in eng
    assert isinstance(m["gpu"]["nvidia_smi"], list)
    assert isinstance(m["conda_envs"], list)
    assert m["reported_at"]


def test_isaac_absent_when_unconfigured(home):
    # No interpreter declared → not installed, never raises.
    got = caps.detect_isaac_lab({"installs": {}})
    assert got["installed"] is False
    assert got["python"] is None


def test_isaac_missing_path(home):
    got = caps.detect_isaac_lab({"installs": {"isaac_lab": {"python": "/no/such/python"}}})
    assert got["installed"] is False
    assert got["python_exists"] is False
