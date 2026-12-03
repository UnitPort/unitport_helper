# -*- coding: utf-8 -*-
"""`unitport doctor` — fail-loud self-check (design §10).

Prints a checklist and returns a non-zero exit code if any *hard* prerequisite
for the current stage is missing. Checks that require live cloud/training state
(cloud reachable, token valid, Isaac deep-probe) are best-effort and reported as
warnings so `doctor` is useful before pairing and before a GPU host exists.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Tuple

from . import __version__, config as _config

OK = "ok"
WARN = "warn"
FAIL = "fail"

_MARK = {OK: "[ok]  ", WARN: "[warn]", FAIL: "[FAIL]"}


def _check_python() -> Tuple[str, str]:
    v = sys.version_info
    if v < (3, 9):
        return FAIL, f"Python {v.major}.{v.minor} < 3.9 (unsupported)"
    return OK, f"Python {v.major}.{v.minor}.{v.micro}"


def _check_toml_reader() -> Tuple[str, str]:
    try:
        import tomllib  # noqa: F401

        return OK, "TOML reader: stdlib tomllib"
    except ModuleNotFoundError:
        try:
            import tomli  # noqa: F401

            return OK, "TOML reader: tomli backport"
        except ModuleNotFoundError:
            return FAIL, "no TOML reader (pip install tomli on Python < 3.11)"


def _check_websockets() -> Tuple[str, str]:
    try:
        import websockets  # noqa: F401

        ver = getattr(__import__("websockets"), "__version__", "unknown")
        return OK, f"websockets {ver} (live link ready)"
    except ModuleNotFoundError:
        return FAIL, "websockets missing — `unitport up` cannot connect (pip install websockets)"


def _check_config_dir() -> Tuple[str, str]:
    d = _config.config_dir()
    try:
        d.mkdir(parents=True, exist_ok=True)
        probe = d / ".doctor_write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return OK, f"config dir writable: {d}"
    except Exception as exc:
        return FAIL, f"config dir not writable ({d}): {exc}"


def _check_isaac(cfg) -> Tuple[str, str]:
    entry = (cfg.get("installs", {}) or {}).get("isaac_lab", {}) or {}
    py = entry.get("python")
    if not py:
        return WARN, "Isaac Lab interpreter not set (`unitport config isaac-python <path>`)"
    if not Path(py).exists():
        return FAIL, f"Isaac Lab interpreter path does not exist: {py}"
    return OK, f"Isaac Lab interpreter: {py}"


def _check_resource_roots(cfg) -> Tuple[str, str]:
    roots = (cfg.get("resource", {}) or {}).get("roots", []) or []
    if not roots:
        return WARN, "no resource roots declared (`unitport config add-root <path>`)"
    missing = [r for r in roots if not Path(r).expanduser().exists()]
    if missing:
        return WARN, f"{len(roots)} root(s) declared, missing: {', '.join(missing)}"
    return OK, f"{len(roots)} resource root(s), all present"


def _check_token() -> Tuple[str, str]:
    try:
        tok = _config.load_token()
    except Exception as exc:
        return FAIL, f"token file unreadable: {exc}"
    if not tok:
        return WARN, "not paired — run `unitport login`"
    uid = tok.get("uid", "?")
    return OK, f"paired (uid={uid}, device={tok.get('device_id', '?')})"


def _check_cloud(cfg) -> Tuple[str, str]:
    """Best-effort reachability of the cloud edge (short timeout)."""
    import urllib.error
    import urllib.request

    url = _config.base_url(cfg)
    try:
        req = urllib.request.Request(url + "/health", method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            if 200 <= resp.status < 500:
                return OK, f"cloud reachable: {url} (HTTP {resp.status})"
            return WARN, f"cloud {url} returned HTTP {resp.status}"
    except urllib.error.HTTPError as exc:
        # A 4xx still proves the edge is up and routing.
        return OK, f"cloud reachable: {url} (HTTP {exc.code})"
    except Exception as exc:
        return WARN, f"cloud not reachable ({url}): {exc.__class__.__name__}"


def collect() -> List[Tuple[str, str]]:
    """Run all checks and return the (status, message) list (no printing).
    Used by the browser widget's Doctor button (via the `configure` verb)."""
    cfg = _config.load_config()
    return [
        _check_python(),
        _check_toml_reader(),
        _check_websockets(),
        _check_config_dir(),
        _check_isaac(cfg),
        _check_resource_roots(cfg),
        _check_token(),
        _check_cloud(cfg),
    ]


def run(verbose: bool = True) -> int:
    """Run all checks; print the report; return process exit code (0 = healthy,
    no FAILs). WARNs do not fail the process."""
    results: List[Tuple[str, str]] = collect()
    from . import term as t

    _color = {OK: t.good, WARN: t.warnc, FAIL: t.bad}
    if verbose:
        print(t.title(f"unitport doctor — v{__version__}") + "\n")
        for status, msg in results:
            paint = _color.get(status, lambda s: s)
            print("  " + paint(_MARK[status]) + " " + (msg if status == OK else paint(msg)))
    fails = sum(1 for s, _ in results if s == FAIL)
    warns = sum(1 for s, _ in results if s == WARN)
    if verbose:
        print()
        if fails:
            print(t.bad(f"  {fails} failure(s), {warns} warning(s) — not ready."))
        elif warns:
            print(t.warnc(f"  0 failures, {warns} warning(s) — usable; address warnings before serving."))
        else:
            print(t.good("  all checks passed — ready to serve."))
    return 1 if fails else 0
