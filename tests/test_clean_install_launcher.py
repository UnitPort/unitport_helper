"""A clean `pip install -U unitport` box can START a local Isaac run.

THE DEFECT. `capabilities.discover_isaac` looked for the launcher at
`$UNITPORT_ISAAC_LAUNCHER`, `A:/111/UnitPort/src/...` (the author's machine) or
`~/UnitPort/src/...`. With Isaac Lab installed but no desktop repo, discovery
returned None and `_build_isaac` raised "Isaac launcher not set/found", telling
the user to run `unitport config isaac-launcher <il_train_launcher.py>` — a file
they do not have. So a local run could not be started at all, and the policy
export fixed in W1-1 was never reachable on the machines it was for.

The payload SHIPS the launcher, and the SSH path already ships it WITH each run.
This gives the local path the same thing.

WHAT THESE TESTS PROVE, and what they do not. They prove the two things that
made the payload copy unusable, and they prove them by RUNNING the launcher's
own code rather than restating it:

  * sys.path — the staged launcher's `parents[4]` is the staged payload root,
    so its self-injection selects the payload's own `application/` tree.
  * PROJECTS_DIR — the launcher's `_resolve_projects_dir` (lifted verbatim out
    of the shipped file and executed; it is stdlib-only) resolves against the
    staged `config/system.ini` and the run dir passes the containment check
    that otherwise exits 2.

They do NOT prove that Isaac Lab itself imports and trains: `isaacsim` /
`isaaclab` are not installed on this machine, and no amount of staging can
substitute for them. That gap is exactly the shape of the `onnxruntime` gap in
`test_payload_finalize_artifact.py`, and it is closed by a probe
(`capabilities.probe_python` reports `isaaclab`) rather than by pretending.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from unitport import capabilities as caps  # noqa: E402
from unitport import payload  # noqa: E402
from unitport.runner import Runner  # noqa: E402


class _Run:
    """The two fields _build_isaac / _stage_local_launcher read."""
    def __init__(self, d: Path):
        self.run_dir = d
        self.run_id = "clean-install-run"
        self.config_file = d / "unitport_env_cfg.py"
        self.spec = {}


@pytest.fixture()
def clean(tmp_path, monkeypatch):
    """A box with NO desktop tree, NO env var, NO config."""
    monkeypatch.setenv("UNITPORT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("UNITPORT_ISAAC_LAUNCHER", raising=False)
    monkeypatch.delenv("UNITPORT_DESKTOP_SRC", raising=False)
    monkeypatch.delenv("UNITPORT_COMPILE_PYTHON", raising=False)
    # Home has no ~/UnitPort checkout and no ~/.unitport_paths.ini.
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path / "fakehome"))
    (tmp_path / "fakehome").mkdir(parents=True, exist_ok=True)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "unitport_env_cfg.py").write_text("# compiled\n", encoding="utf-8")
    return run_dir


def test_discovery_finds_no_desktop_launcher_on_a_clean_box(clean):
    """The premise: without a desktop tree there is nothing to discover."""
    found = caps.discover_isaac()
    assert not found.get("launcher"), (
        "a desktop launcher was discovered on a box that has none — the fixture "
        "is not clean, so the rest of this file would prove nothing: %r" % found)
    # …but the wheel's own copy is reported, so the banner can say a run is
    # possible with no configuration at all.
    assert found.get("launcher_shipped"), found
    assert Path(found["launcher_shipped"]).is_file(), found


def test_build_isaac_resolves_a_usable_launcher_with_no_configuration(clean, monkeypatch):
    """THE ACCEPTANCE CLAIM: no desktop tree, no env var, no config."""
    py = clean.parent / "isaac" / "python.exe"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("", encoding="utf-8")

    class _Ctx:
        cfg = {"installs": {"isaac_lab": {"python": str(py)}}}   # NO launcher key

    r = Runner.__new__(Runner)
    r.ctx = _Ctx()
    monkeypatch.setattr(Runner, "_launch_args", lambda self, run, wd, lane: None)
    cmd, kw = r._build_isaac(_Run(clean))

    launcher = Path(cmd[1])
    assert launcher.is_file(), cmd
    assert launcher.name == "il_train_launcher.py", cmd
    # It is the wheel's copy, staged into THIS run — not a desktop tree.
    assert payload.REMOTE_SUBDIR in launcher.parts, launcher
    assert str(clean) in str(launcher), launcher
    blob = json.dumps([str(c) for c in cmd]).replace("\\\\", "/")
    for dead in ("UnitPort/src", ".venv311"):
        assert dead not in blob, (dead, blob)


def test_the_staged_launcher_self_injects_the_staged_payload_root(clean, monkeypatch):
    """sys.path contract: parents[4] must BE the staged payload root, because
    that is also the application/ tree the subprocess will import."""
    r = Runner.__new__(Runner)
    r.ctx = type("C", (), {"cfg": {}})()
    launcher = r._stage_local_launcher(_Run(clean))
    assert launcher.resolve().parents[4] == (clean / payload.REMOTE_SUBDIR).resolve(), launcher
    # And the tree it selects is really there.
    assert (launcher.resolve().parents[4] / "application" / "training").is_dir()


def test_projects_dir_resolves_and_the_config_passes_containment(clean):
    """The second dependency, proved by RUNNING the launcher's own resolver.

    `_resolve_projects_dir` is defined inside the shipped launcher's main().
    It is lifted verbatim (never re-typed) and executed with `_SRC_ROOT` bound
    to the staged payload root. Without the staged system.ini it raises
    "USER_CONFIG_DIR not configured", and the launcher then refuses the config
    with exit 2 — so this is the check that decides whether a run starts.
    """
    r = Runner.__new__(Runner)
    r.ctx = type("C", (), {"cfg": {}})()
    run = _Run(clean)
    launcher = r._stage_local_launcher(run)
    src_root = launcher.resolve().parents[4]

    text = launcher.read_text(encoding="utf-8")
    m = re.search(r"\n(    def _resolve_projects_dir\(\).*?\n        return \(user_cfg / \"projects\"\)\.resolve\(\)\n)",
                  text, re.S)
    assert m, "the launcher's _resolve_projects_dir moved; this guard is stale"
    fn_src = textwrap.dedent(m.group(1))

    probe = (
        "import sys, json\n"
        "from pathlib import Path as _Path\n"
        "_SRC_ROOT = _Path(%r)\n" % str(src_root)
        + fn_src
        + "\n"
        "p = _resolve_projects_dir()\n"
        "cfg = _Path(%r).resolve()\n" % str(run.config_file)
        + "print('RESULT' + json.dumps({'projects': str(p), "
          "'contained': cfg.is_relative_to(p)}))\n"
    )
    pf = clean / "_probe_projects_dir.py"
    pf.write_text(probe, encoding="utf-8")
    p = subprocess.run([sys.executable, "-X", "utf8", str(pf)],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    line = [l for l in (p.stdout or "").splitlines() if l.startswith("RESULT")]
    assert line, "the launcher's own resolver failed:\n" + (p.stderr or p.stdout)[-900:]
    got = json.loads(line[0][len("RESULT"):])
    assert Path(got["projects"]).resolve() == clean.resolve(), got
    assert got["contained"] is True, (
        "the compiled config is not under PROJECTS_DIR, so the launcher would "
        "exit(2) — the staged system.ini is not doing its job: %r" % got)


def test_an_explicitly_configured_launcher_still_wins(clean, monkeypatch):
    """A developer pointing at their own checkout is a statement of intent."""
    mine = clean.parent / "mine" / "il_train_launcher.py"
    mine.parent.mkdir(parents=True, exist_ok=True)
    mine.write_text("# my own\n", encoding="utf-8")
    py = clean.parent / "isaac" / "python.exe"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("", encoding="utf-8")

    class _Ctx:
        cfg = {"installs": {"isaac_lab": {"python": str(py), "launcher": str(mine)}}}

    r = Runner.__new__(Runner)
    r.ctx = _Ctx()
    monkeypatch.setattr(Runner, "_launch_args", lambda self, run, wd, lane: None)
    cmd, kw = r._build_isaac(_Run(clean))
    assert Path(cmd[1]) == mine, cmd
    assert not (clean / payload.REMOTE_SUBDIR).exists(), (
        "the payload was staged even though a launcher was explicitly configured")


def test_env_var_still_wins_for_discovery(clean, monkeypatch):
    mine = clean.parent / "envmine" / "il_train_launcher.py"
    mine.parent.mkdir(parents=True, exist_ok=True)
    mine.write_text("# env\n", encoding="utf-8")
    monkeypatch.setenv("UNITPORT_ISAAC_LAUNCHER", str(mine))
    assert Path(caps.discover_isaac()["launcher"]) == mine


def test_no_author_machine_path_is_shipped():
    """The literals W1-1 removed from finalizeshim.py, gone from here too.

    Only executable lines are scanned: the comments that RECORD the removed
    literal are the point, not a regression.
    """
    import glob
    bad = []
    for f in glob.glob(str(Path(__file__).resolve().parents[1] / "unitport" / "*.py")):
        for i, line in enumerate(Path(f).read_text(encoding="utf-8").split("\n"), 1):
            code = line.split("#", 1)[0]
            if "A:/111" in code or "A:\\111" in code:
                bad.append("%s:%d %s" % (Path(f).name, i, line.strip()[:90]))
    assert not bad, "author-machine paths in shipped code:\n" + "\n".join(bad)
