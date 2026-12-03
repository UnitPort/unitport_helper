# -*- coding: utf-8 -*-
"""Login-time self-update check: version gate, prompt behaviour, fail-soft.

The contract under test (selfupdate.check_on_login):
  None  → caller proceeds with the normal login flow
  int   → command was re-run post-update; caller returns it verbatim
and NOTHING in the failure space (offline, weird versions, pip failure,
non-interactive stdin) may block or abort the login.
"""

import sys

import pytest

from unitport import selfupdate as su


class _TtyStdin:
    def isatty(self):
        return True


class _PipeStdin:
    def isatty(self):
        return False


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("UNITPORT_NO_UPDATE_CHECK", raising=False)
    monkeypatch.delenv("UNITPORT_UPDATED", raising=False)


# --- version gate -----------------------------------------------------------
def test_is_newer_basic():
    assert su.is_newer("0.0.21", "0.0.20")
    assert not su.is_newer("0.0.20", "0.0.20")
    assert not su.is_newer("0.0.19", "0.0.20")
    assert su.is_newer("0.1.0", "0.0.99")
    assert su.is_newer("1.0", "0.9.9")


def test_is_newer_exotic_versions_never_nag():
    # rc/dev/None on either side → False (skip, do not prompt)
    assert not su.is_newer("0.0.21rc1", "0.0.20")
    assert not su.is_newer(None, "0.0.20")
    assert not su.is_newer("0.0.21", "0.0.20.dev1")


# --- skip paths (must not even fetch) ---------------------------------------
def test_skip_when_disabled_by_env(monkeypatch):
    monkeypatch.setenv("UNITPORT_NO_UPDATE_CHECK", "1")
    monkeypatch.setattr(su, "fetch_latest", lambda *a, **k: pytest.fail("must not fetch"))
    assert su.check_on_login() is None


def test_skip_in_rerun_child(monkeypatch):
    monkeypatch.setenv("UNITPORT_UPDATED", "1")
    monkeypatch.setattr(su, "fetch_latest", lambda *a, **k: pytest.fail("must not fetch"))
    assert su.check_on_login() is None


# --- fail-soft paths --------------------------------------------------------
def test_continue_when_offline(monkeypatch):
    monkeypatch.setattr(su, "fetch_latest", lambda *a, **k: None)
    assert su.check_on_login() is None


def test_continue_when_up_to_date(monkeypatch):
    monkeypatch.setattr(su, "fetch_latest", lambda *a, **k: su.__version__)
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("must not prompt"))
    assert su.check_on_login() is None


def test_non_interactive_notes_but_never_prompts(monkeypatch, capsys):
    monkeypatch.setattr(su, "fetch_latest", lambda *a, **k: "99.0.0")
    monkeypatch.setattr(sys, "stdin", _PipeStdin())
    monkeypatch.setattr("builtins.input", lambda *a: pytest.fail("must not prompt"))
    assert su.check_on_login() is None
    assert "update available" in capsys.readouterr().out


# --- interactive prompt -----------------------------------------------------
def test_answer_n_continues_login(monkeypatch):
    monkeypatch.setattr(su, "fetch_latest", lambda *a, **k: "99.0.0")
    monkeypatch.setattr(sys, "stdin", _TtyStdin())
    monkeypatch.setattr("builtins.input", lambda *a: "n")
    monkeypatch.setattr(su, "_run_pip", lambda: pytest.fail("must not pip on 'n'"))
    assert su.check_on_login() is None


def test_answer_yes_updates_and_reruns(monkeypatch):
    calls = []
    monkeypatch.setattr(su, "fetch_latest", lambda *a, **k: "99.0.0")
    monkeypatch.setattr(sys, "stdin", _TtyStdin())
    monkeypatch.setattr("builtins.input", lambda *a: "")  # bare Enter = default Y
    monkeypatch.setattr(su, "_run_pip", lambda: calls.append("pip") or 0)
    monkeypatch.setattr(su, "_rerun_cli", lambda: calls.append("rerun") or 42)
    assert su.check_on_login() == 42
    assert calls == ["pip", "rerun"]


def test_pip_failure_warns_and_continues(monkeypatch, capsys):
    monkeypatch.setattr(su, "fetch_latest", lambda *a, **k: "99.0.0")
    monkeypatch.setattr(sys, "stdin", _TtyStdin())
    monkeypatch.setattr("builtins.input", lambda *a: "y")
    monkeypatch.setattr(su, "_run_pip", lambda: 1)
    monkeypatch.setattr(su, "_rerun_cli", lambda: pytest.fail("must not rerun after failed pip"))
    assert su.check_on_login() is None
    assert "update failed" in capsys.readouterr().out


def test_eof_at_prompt_continues(monkeypatch):
    def _eof(*a):
        raise EOFError

    monkeypatch.setattr(su, "fetch_latest", lambda *a, **k: "99.0.0")
    monkeypatch.setattr(sys, "stdin", _TtyStdin())
    monkeypatch.setattr("builtins.input", _eof)
    assert su.check_on_login() is None
