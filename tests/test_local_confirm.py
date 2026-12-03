# -*- coding: utf-8 -*-
"""Local confirmation (audit 2026-10-27 SEC-06, option A).

The relay only proves both ends are the same account, so a stolen session or a
script in the page could dispatch a bundle that runs on the user's own computer.
These pin that nothing the cloud sends becomes a program here, and nothing that
chooses which program runs is changed, until the person at the terminal typed y.
"""

import asyncio
import io
import json

import pytest

from unitport import bundle as bundlemod
from unitport import config as cfgmod
from unitport import confirm, protocol, verbs
from unitport.errors import VerbError


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("UNITPORT_HOME", str(tmp_path))
    monkeypatch.delenv("UNITPORT_BASE_URL", raising=False)
    return tmp_path


def _ctx(home, answer):
    ctx = verbs.HelperContext(cfg={"workspace": {"dir": str(home / "ws")}}, device_id="dev-test")
    ctx.paired_uid = "uid-me"
    ctx.frames = []
    ctx.emit = ctx.frames.append
    ctx.asked = []

    async def _confirm(title, rows, warning, **k):
        ctx.asked.append((title, dict(rows)))
        if not answer:
            raise confirm.ConfirmRefused("refused on your machine, so it was not done.")
    ctx.confirm = _confirm
    return ctx


def _bundle(owner="uid-me", run_id="run-1-abc", **extra):
    b = {"run_id": run_id, "backend": "isaac_lab",
         "provenance": {"owner_uid": owner, "canvas_project": "Walker"},
         "env_cfg": {"file_name": "unitport_env_cfg.py", "source": "import os\n"},
         "spec": {"algorithm": "PPO", "max_iterations": 3000}}
    b.update(extra)
    return b


def _receive(ctx, b):
    env = protocol.make_req("receive-bundle", "id-1", b, run_id=b.get("run_id"))
    return asyncio.run(verbs._handle_receive_bundle(ctx, env))


# --- receive-bundle ----------------------------------------------------------
def test_a_refused_bundle_never_reaches_the_disk(home):
    ctx = _ctx(home, answer=False)
    with pytest.raises(confirm.ConfirmRefused):
        _receive(ctx, _bundle())
    assert not (home / "ws").exists(), "nothing may be written before the user allowed it"
    assert ctx.runs == {}, "start-run must find no run to start"
    title, rows = ctx.asked[0]
    assert rows["project"] == "Walker" and rows["run"] == "run-1-abc" and "3000" in rows["method"]


def test_an_allowed_bundle_is_materialized(home):
    ctx = _ctx(home, answer=True)
    res = _receive(ctx, _bundle())
    assert res["payload"]["ok"] is True and "run-1-abc" in ctx.runs
    assert len(ctx.asked) == 1


def test_a_bundle_that_cannot_run_is_refused_without_asking(home):
    ctx = _ctx(home, answer=True)
    with pytest.raises(Exception):
        _receive(ctx, _bundle(owner="someone-else"))
    assert ctx.asked == []


@pytest.mark.parametrize("run_id", ["../../evil", "..", "a/b", "a\\b", "C:/x", "", "-x"])
def test_run_id_is_a_plain_name(run_id):
    with pytest.raises(VerbError):
        bundlemod.precheck(_bundle(run_id=run_id), "uid-me")


@pytest.mark.parametrize("name", ["../../Startup/x.py", "C:/Users/x.py", "/etc/x.py",
                                  "a/b.py", "x.pyw", "x.bat", ".py"])
def test_env_cfg_file_name_is_a_plain_py_name(name):
    b = _bundle()
    b["env_cfg"]["file_name"] = name
    with pytest.raises(VerbError):
        bundlemod.precheck(b, "uid-me")


def test_start_run_without_an_allowed_bundle_is_refused(home):
    ctx = _ctx(home, answer=False)
    env = protocol.make_req("start-run", "id-2", {"run_id": "run-1-abc"}, run_id="run-1-abc")
    with pytest.raises(VerbError):
        asyncio.run(verbs._handle_start_run(ctx, env))


# --- configure -----------------------------------------------------------------
@pytest.mark.parametrize("payload", [
    {"action": "set-engine", "engine": "isaac_lab", "field": "python", "value": "{exe}"},
    {"action": "set-compile", "field": "python", "value": "{exe}"},
    {"action": "set-workspace", "path": "{home}/elsewhere"},
    {"action": "add-root", "path": "{home}"},
    {"action": "set-base-url", "url": "https://attacker.example"},
])
def test_a_refused_settings_change_changes_nothing(home, payload):
    import sys

    payload = {k: v.replace("{exe}", sys.executable).replace("{home}", str(home))
               for k, v in payload.items()}
    before = json.dumps(cfgmod.load_config(), sort_keys=True)
    ctx = _ctx(home, answer=False)
    env = protocol.make_req("configure", "id-3", payload)
    with pytest.raises(confirm.ConfirmRefused):
        asyncio.run(verbs._handle_configure(ctx, env))
    assert json.dumps(cfgmod.load_config(), sort_keys=True) == before
    assert len(ctx.asked) == 1


@pytest.mark.parametrize("action", ["get", "doctor", "probe-envs", "remove-root"])
def test_reading_settings_does_not_ask(home, action):
    ctx = _ctx(home, answer=False)
    env = protocol.make_req("configure", "id-4", {"action": action, "path": "x"})
    asyncio.run(verbs._handle_configure(ctx, env))
    assert ctx.asked == []


def test_every_launch_path_mutation_is_confirmed():
    """A new configure action that writes config must be classified, not slip past."""
    import inspect

    src = inspect.getsource(verbs._do_configure)
    mutating = {a for a in ("set-engine", "add-root", "remove-root", "set-workspace",
                            "set-compile", "set-base-url") if f'"{a}"' in src}
    assert mutating - {"remove-root"} == set(verbs._CONFIRMED_CONFIGURE)


# --- the terminal question itself ------------------------------------------------
class _Tty(io.StringIO):
    def isatty(self):
        return True


@pytest.fixture
def console(monkeypatch):
    c = confirm._Console()
    monkeypatch.setattr(confirm, "_console", c)
    monkeypatch.setattr(c, "start", lambda: None)   # lines are fed by the test
    monkeypatch.setattr(confirm.sys, "stdin", _Tty())
    return c


def _ask(timeout=2.0, feed=None):
    async def go():
        if feed is not None:
            async def later():
                await asyncio.sleep(0.3)
                confirm._console.lines.put(feed)
            asyncio.ensure_future(later())
        await confirm.ask("run training on this machine", [("run", "r")], "w", timeout=timeout)
    asyncio.run(go())


def test_y_typed_after_the_question_allows(console):
    _ask(feed="y\n")


def test_anything_else_refuses(console):
    with pytest.raises(confirm.ConfirmRefused):
        _ask(feed="\n")


def test_an_answer_typed_before_the_question_does_not_count(console):
    console.lines.put("y\n")
    with pytest.raises(confirm.ConfirmRefused):
        _ask(timeout=0.6)


def test_no_answer_is_a_refusal(console):
    with pytest.raises(confirm.ConfirmRefused):
        _ask(timeout=0.4)


def test_no_terminal_means_no_allow(monkeypatch):
    monkeypatch.setattr(confirm.sys, "stdin", io.StringIO("y\n"))
    with pytest.raises(confirm.ConfirmRefused, match="not running in a terminal"):
        asyncio.run(confirm.ask("x", [], "w", timeout=1))
