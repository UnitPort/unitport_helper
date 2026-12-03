# -*- coding: utf-8 -*-
"""Helper-token storage (§15.11 / T5).

Since §15 the helper token unlocks every SSH credential the account has bound,
so it belongs in the OS credential store rather than a plaintext file. These
tests pin the three properties that matter: the store is actually used when
present, an existing plaintext file is migrated and then REMOVED, and a machine
with no store still works (and is honest about it).
"""

import json

import pytest

from unitport import config as cfgmod, secretstore


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNITPORT_HOME", str(tmp_path))
    return tmp_path


class FakeStore:
    """An in-memory stand-in for Credential Manager / Keychain / Secret Service."""

    def __init__(self):
        self.data = {}

    def install(self, monkeypatch):
        monkeypatch.setattr(secretstore, "get_json", lambda k: self.data.get(k))
        monkeypatch.setattr(secretstore, "set_json", lambda k, v: self.data.__setitem__(k, v))
        monkeypatch.setattr(secretstore, "delete", lambda k: self.data.pop(k, None))
        monkeypatch.setattr(secretstore, "describe", lambda: "fake store")
        return self


def test_token_goes_to_the_store_and_not_to_disk(home, monkeypatch):
    store = FakeStore().install(monkeypatch)
    cfgmod.save_token({"access_token": "abc", "uid": "u1"})
    assert store.data["helper-token"]["access_token"] == "abc"
    assert not cfgmod.token_path().exists(), "no plaintext copy is left behind"
    assert cfgmod.load_token()["uid"] == "u1"


def test_an_existing_plaintext_token_is_migrated_then_deleted(home, monkeypatch):
    # Simulate an install from before this change: a token.json on disk.
    path = cfgmod.token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"access_token": "legacy", "uid": "u9"}), encoding="utf-8")

    store = FakeStore().install(monkeypatch)
    tok = cfgmod.load_token()
    assert tok["access_token"] == "legacy", "the user stays paired across the migration"
    assert store.data["helper-token"]["access_token"] == "legacy"
    assert not path.exists(), "the plaintext copy is gone once the store has it"


def test_a_failed_store_write_leaves_the_user_paired(home, monkeypatch):
    """Migration is opportunistic. If the store rejects the write we must keep
    working off the file rather than lock the user out of their own helper."""
    path = cfgmod.token_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"access_token": "legacy"}), encoding="utf-8")

    def boom(_k, _v):
        raise secretstore.StoreUnavailable("nope")

    monkeypatch.setattr(secretstore, "get_json", lambda k: None)
    monkeypatch.setattr(secretstore, "set_json", boom)
    assert cfgmod.load_token()["access_token"] == "legacy"
    assert path.exists(), "the fallback file survives a failed migration"


def test_no_store_falls_back_to_the_file_and_says_so(home, monkeypatch):
    monkeypatch.setenv(secretstore.FORCE_ENV, "file")
    assert secretstore.backend() == "file"
    assert "no OS credential store" in secretstore.describe()
    with pytest.raises(secretstore.StoreUnavailable):
        secretstore.get("helper-token")
    cfgmod.save_token({"access_token": "x"})
    assert cfgmod.token_path().exists()
    assert cfgmod.load_token()["access_token"] == "x"


def test_clear_token_wipes_both_places(home, monkeypatch):
    store = FakeStore().install(monkeypatch)
    cfgmod.save_token({"access_token": "x"})
    cfgmod.token_path().parent.mkdir(parents=True, exist_ok=True)
    cfgmod.token_path().write_text("{}", encoding="utf-8")   # a stale leftover
    cfgmod.clear_token()
    assert "helper-token" not in store.data
    assert not cfgmod.token_path().exists()


def test_backend_selection_is_overridable(monkeypatch):
    for name in ("file", "windows", "macos", "secret-service"):
        monkeypatch.setenv(secretstore.FORCE_ENV, name)
        assert secretstore.backend() == name


# --- the real thing, on whatever platform we are actually running ------------
def test_real_os_store_roundtrip(monkeypatch):
    """Exercises the actual platform code path (ctypes on Windows, the CLIs
    elsewhere). Skipped when the machine has no store. Uses a throwaway key and
    always cleans up, so it never touches a real helper's credential."""
    monkeypatch.delenv(secretstore.FORCE_ENV, raising=False)
    if secretstore.backend() == "file":
        pytest.skip("no OS credential store on this machine")
    key = "pytest-throwaway-token"
    try:
        secretstore.set(key, '{"access_token":"round-trip","n":1}')
        assert json.loads(secretstore.get(key))["access_token"] == "round-trip"
        secretstore.set(key, '{"access_token":"updated"}')   # overwrite in place
        assert json.loads(secretstore.get(key))["access_token"] == "updated"
    finally:
        secretstore.delete(key)
    assert secretstore.get(key) is None, "delete really removes it"
