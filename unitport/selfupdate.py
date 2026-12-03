# -*- coding: utf-8 -*-
"""Login-time self-update check (PyPI) — never blocks, never breaks login.

`unitport login` asks PyPI (3 s budget) whether a newer release exists. If so,
a green interception prompt offers [Y/n]:
  Y / Enter → ``python -m pip install -U unitport``, then the SAME command line
              is re-run in a child process so the NEW code serves this login
              (the running process still has the old modules imported);
  n         → continue the current login untouched.

Everything that can go wrong (offline box, PyPI down, JSON drift, pip failure,
no tty) degrades to "skip / warn and continue" — an update offer must never
lock a user out of their own machine. Escape hatches:
  UNITPORT_NO_UPDATE_CHECK=1  disables the check entirely (CI / scripts);
  UNITPORT_UPDATED=1          set on the re-run child to prevent prompt loops.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import urllib.request

from . import __version__
from . import term as _t

PYPI_JSON_URL = "https://pypi.org/pypi/unitport/json"
FETCH_TIMEOUT_S = 3.0


def _parse(version):
    """'0.0.20' → (0, 0, 20); None for anything not plain dotted ints."""
    try:
        return tuple(int(p) for p in version.strip().split("."))
    except (AttributeError, ValueError):
        return None


def is_newer(latest, current) -> bool:
    a, b = _parse(latest), _parse(current)
    if a is None or b is None:
        return False  # dev/rc/exotic versions: never nag
    return a > b


def fetch_latest(timeout: float = FETCH_TIMEOUT_S):
    """Latest release version string from PyPI, or None on any failure."""
    try:
        req = urllib.request.Request(PYPI_JSON_URL, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.load(resp)["info"]["version"]
    except Exception:
        return None  # offline / PyPI down / schema drift — silently skip


def _run_pip() -> int:
    # `python -m pip` (not a pip.exe) so the upgrade lands in THIS interpreter's
    # site-packages; pip stashes in-use launcher exes via rename, so upgrading
    # the very package that is running works on Windows too.
    return subprocess.call([sys.executable, "-m", "pip", "install", "-U", "unitport"])


def _rerun_cli() -> int:
    env = dict(os.environ, UNITPORT_UPDATED="1")
    return subprocess.call([sys.executable, "-m", "unitport", *sys.argv[1:]], env=env)


def check_on_login():
    """None → proceed with the normal login flow. int → the command was already
    re-run on the new version; the caller must return this exit code as-is."""
    if os.environ.get("UNITPORT_NO_UPDATE_CHECK") or os.environ.get("UNITPORT_UPDATED"):
        return None
    latest = fetch_latest()
    if not latest or not is_newer(latest, __version__):
        return None
    if not (hasattr(sys.stdin, "isatty") and sys.stdin.isatty()):
        # non-interactive (service / piped): never block on input
        print(_t.dim(f"  update available: v{__version__} → v{latest}  (pip install -U unitport)"))
        return None
    print(_t.good(f"  A new version of unitport is available: v{__version__} → v{latest}"))
    try:
        answer = input(_t.good("  Update now? [Y/n] ")).strip().lower()
    except EOFError:
        return None
    if answer in ("n", "no"):
        return None
    print(_t.dim("  updating via pip ..."))
    if _run_pip() != 0:
        print(_t.warnc(
            f"  update failed - continuing login with v{__version__}. "
            f"Manual: {sys.executable} -m pip install -U unitport"))
        return None
    print(_t.good(f"  updated to v{latest} - restarting login on the new version."))
    return _rerun_cli()
