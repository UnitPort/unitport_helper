import os
import stat

import pytest

from unitport import config as cfgmod
from unitport.errors import ConfigError


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNITPORT_HOME", str(tmp_path))
    monkeypatch.delenv("UNITPORT_BASE_URL", raising=False)
    return tmp_path


def test_config_roundtrip_nested_tables(home):
    cfg = cfgmod.set_engine_python("isaac_lab", r"C:\isaac\python.exe")
    assert cfg["installs"]["isaac_lab"]["python"] == "C:/isaac/python.exe"
    # Reloading parses the TOML we wrote back into the same structure.
    reloaded = cfgmod.load_config()
    assert reloaded["installs"]["isaac_lab"]["python"] == "C:/isaac/python.exe"


def test_add_resource_root_dedupes(home):
    cfgmod.add_resource_root(r"A:\robots")
    cfg = cfgmod.add_resource_root("A:/robots")  # same, forward-slash form
    assert cfg["resource"]["roots"] == ["A:/robots"]


def test_base_url_precedence(home, monkeypatch):
    cfgmod.set_base_url("https://config.example")
    assert cfgmod.base_url() == "https://config.example"
    monkeypatch.setenv("UNITPORT_BASE_URL", "https://env.example/")
    assert cfgmod.base_url() == "https://env.example"


def test_device_id_stable(home):
    a = cfgmod.get_or_create_device_id()
    b = cfgmod.get_or_create_device_id()
    assert a == b and len(a) == 32


def test_token_roundtrip_and_perms(home):
    cfgmod.save_token({"access_token": "secret", "uid": "u1", "device_id": "d1"})
    tok = cfgmod.load_token()
    assert tok["access_token"] == "secret"
    if os.name != "nt":  # POSIX: token must be 0600
        mode = stat.S_IMODE(os.stat(cfgmod.token_path()).st_mode)
        assert mode == 0o600
    cfgmod.clear_token()
    assert cfgmod.load_token() is None


def test_malformed_toml_fails_loud(home):
    cfgmod.config_path().parent.mkdir(parents=True, exist_ok=True)
    cfgmod.config_path().write_text("this is = = not toml", encoding="utf-8")
    with pytest.raises(ConfigError):
        cfgmod.load_config()


def test_desktop_user_config_dir_reads_ini(tmp_path, monkeypatch):
    import pathlib

    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: tmp_path))
    (tmp_path / ".unitport_paths.ini").write_text(
        "[Resources]\nuser_config_dir = A:/foo/bar\n", encoding="utf-8"
    )
    assert cfgmod.desktop_user_config_dir() == "A:/foo/bar"


def test_desktop_user_config_dir_absent(tmp_path, monkeypatch):
    import pathlib

    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: tmp_path))
    assert cfgmod.desktop_user_config_dir() is None
