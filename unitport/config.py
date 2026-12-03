# -*- coding: utf-8 -*-
"""Configuration, secret token, and device-identity management.

Layout (under the OS config dir, overridable via ``UNITPORT_HOME``):
    config.toml   human-editable: cloud URL, engine interpreters, resource roots
    token.json    the helper token — SECRET, chmod 600 (POSIX). Never printed.
    device.json   the persistent device_id — non-secret, stable across logins.

Design refs: §3 (token落地, chmod 600), §10 (`unitport config`), §6/§7
(resource_roots as the registered scan roots / path-escape boundary).
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import stat
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

from . import DEFAULT_BASE_URL
from .errors import ConfigError

# --- TOML reader: stdlib on 3.11+, ``tomli`` backport below --------------------
try:  # pragma: no cover - trivial import shim
    import tomllib as _toml_reader  # type: ignore[attr-defined]
except ModuleNotFoundError:  # pragma: no cover
    try:
        import tomli as _toml_reader  # type: ignore[no-redef]
    except ModuleNotFoundError:  # pragma: no cover
        _toml_reader = None  # doctor reports this; load() fails loud if needed


CONFIG_NAME = "config.toml"
TOKEN_NAME = "token.json"
DEVICE_NAME = "device.json"


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
def config_dir() -> Path:
    """Resolve the per-user config directory (created lazily by writers)."""
    override = os.environ.get("UNITPORT_HOME")
    if override:
        return Path(override).expanduser()
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "unitport"
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "unitport"


def config_path() -> Path:
    return config_dir() / CONFIG_NAME


def token_path() -> Path:
    return config_dir() / TOKEN_NAME


def device_path() -> Path:
    return config_dir() / DEVICE_NAME


def _ensure_dir() -> Path:
    d = config_dir()
    d.mkdir(parents=True, exist_ok=True)
    return d


def _atomic_write(path: Path, text: str, *, secret: bool = False) -> None:
    """Write ``text`` to ``path`` atomically (tmp + os.replace), optionally 600."""
    _ensure_dir()
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    if secret and os.name != "nt":
        os.chmod(tmp, stat.S_IRUSR | stat.S_IWUSR)  # 0o600 before it lands
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Minimal TOML writer (reader is stdlib/tomli; we own the small write surface)
# ---------------------------------------------------------------------------
def _fmt_str(s: str) -> str:
    esc = s.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{esc}"'


def _fmt_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        return _fmt_str(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt_value(x) for x in v) + "]"
    raise ConfigError(f"cannot serialize TOML value of type {type(v).__name__}: {v!r}")


def _toml_dumps(data: Dict[str, Any], _prefix: str = "") -> str:
    """Serialize a nested dict to TOML. Scalars precede sub-tables at each level;
    nested dicts become dotted-header tables (`[installs.isaac_lab]`)."""
    scalars = {k: v for k, v in data.items() if not isinstance(v, dict)}
    tables = {k: v for k, v in data.items() if isinstance(v, dict)}
    lines = [f"{k} = {_fmt_value(v)}" for k, v in scalars.items()]
    for k, v in tables.items():
        header = f"{_prefix}{k}"
        body = _toml_dumps(v, _prefix=header + ".")
        lines.append("")
        lines.append(f"[{header}]")
        if body:
            lines.append(body)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def default_config() -> Dict[str, Any]:
    return {
        "cloud": {"base_url": DEFAULT_BASE_URL},
        # installs.<engine>.python — declared via `unitport config`, e.g.
        #   [installs.isaac_lab] python = "C:/isaac/python.exe"
        "installs": {},
        # resource.roots — the ONLY paths helper:// asset resolution may touch
        # (§7 path-escape boundary). Empty until the user declares them.
        "resource": {"roots": []},
        "workspace": {"dir": str(config_dir() / "workspace")},
    }


def _deep_merge(base: Dict[str, Any], over: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config() -> Dict[str, Any]:
    """Load config.toml merged over defaults. Missing file → defaults."""
    path = config_path()
    if not path.exists():
        return default_config()
    if _toml_reader is None:
        raise ConfigError(
            "no TOML reader available: install `tomli` (Python < 3.11) — "
            "`pip install tomli`"
        )
    try:
        with open(path, "rb") as fh:
            data = _toml_reader.load(fh)
    except Exception as exc:  # malformed TOML → fail loud
        raise ConfigError(f"failed to parse {path}: {exc}") from exc
    return _deep_merge(default_config(), data)


def save_config(cfg: Dict[str, Any]) -> Path:
    path = config_path()
    header = (
        "# unitport config — see `unitport config` / local_helper_design.md §10.\n"
        "# Paths use forward slashes (valid on Windows too).\n\n"
    )
    _atomic_write(path, header + _toml_dumps(cfg) + "\n")
    return path


def _norm_path(p: str) -> str:
    """Store paths with forward slashes to avoid TOML backslash escaping pain."""
    return str(p).replace("\\", "/")


_PATH_FIELDS = frozenset({"python", "launcher", "src_root"})


def set_engine_field(engine: str, field: str, value: str) -> Dict[str, Any]:
    """Set one field of an engine install block, e.g.
    ``set_engine_field("isaac_lab", "launcher", "…/il_train_launcher.py")``.
    Path-like fields are normalized to forward slashes."""
    cfg = load_config()
    block = cfg.setdefault("installs", {}).setdefault(engine, {})
    block[field] = _norm_path(value) if field in _PATH_FIELDS else value
    save_config(cfg)
    return cfg


def set_engine_python(engine: str, python_path: str) -> Dict[str, Any]:
    return set_engine_field(engine, "python", python_path)


def add_resource_root(root: str) -> Dict[str, Any]:
    cfg = load_config()
    roots = cfg.setdefault("resource", {}).setdefault("roots", [])
    norm = _norm_path(Path(root).expanduser())
    if norm not in roots:
        roots.append(norm)
    save_config(cfg)
    return cfg


def remove_resource_root(root: str) -> Dict[str, Any]:
    cfg = load_config()
    roots = cfg.setdefault("resource", {}).setdefault("roots", [])
    norm = _norm_path(Path(root).expanduser())
    cfg["resource"]["roots"] = [r for r in roots if r != norm and r != root]
    save_config(cfg)
    return cfg


def set_compile_field(field: str, value: str) -> Dict[str, Any]:
    """Set a ``[compile]`` field (``backend_dir`` / ``user_config_dir`` /
    ``repo_dir``) — the local-compile bridge paths (compileshim)."""
    cfg = load_config()
    cfg.setdefault("compile", {})[field] = _norm_path(value)
    save_config(cfg)
    return cfg


def set_base_url(url: str) -> Dict[str, Any]:
    cfg = load_config()
    cfg.setdefault("cloud", {})["base_url"] = url
    save_config(cfg)
    return cfg


def set_workspace(dir_path: str) -> Dict[str, Any]:
    """Set the workspace root. For Isaac runs this MUST sit under the desktop
    PROJECTS_DIR, or the launcher rejects the materialized env-cfg (§9 boundary)."""
    cfg = load_config()
    cfg.setdefault("workspace", {})["dir"] = _norm_path(Path(dir_path).expanduser())
    save_config(cfg)
    return cfg


def set_tool(name: str, path: str) -> Dict[str, Any]:
    """Pin an external binary the helper shells out to (currently only
    `cloudflared`). Exists because a background daemon does not necessarily
    inherit the PATH the user's terminal has, and chasing that is worse than
    letting them state the path once."""
    cfg = load_config()
    cfg.setdefault("tools", {})[str(name)] = str(path)
    save_config(cfg)
    return cfg


def set_remote_target(target_id: str, profile: Dict[str, Any]) -> Dict[str, Any]:
    """Cache what `test-compute-target` discovered about a bound cloud server
    (§15) — remote python / launcher / isaac_lab_path / gpu — keyed by the
    cloud target id, so a later `start-run {target}` knows how to launch there.
    Only TOML-serializable scalars/lists; drop everything else."""
    cfg = load_config()
    clean = {k: v for k, v in (profile or {}).items() if isinstance(v, (str, int, float, bool, list))}
    cfg.setdefault("remote_targets", {})[str(target_id)] = clean
    save_config(cfg)
    return cfg


def get_remote_target(target_id: str, cfg: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    cfg = cfg if cfg is not None else load_config()
    return (cfg.get("remote_targets", {}) or {}).get(str(target_id))


def base_url(cfg: Optional[Dict[str, Any]] = None) -> str:
    """Effective cloud base URL: env override > config > default."""
    env = os.environ.get("UNITPORT_BASE_URL")
    if env:
        return env.rstrip("/")
    cfg = cfg if cfg is not None else load_config()
    return str(cfg.get("cloud", {}).get("base_url", DEFAULT_BASE_URL)).rstrip("/")


def desktop_user_config_dir() -> Optional[str]:
    """Read the desktop app's projects / baked-data dir from
    ``~/.unitport_paths.ini`` ``[Resources] user_config_dir``. That dir holds
    ``registers/robots_custom.json`` (compile baked data) AND the PROJECTS_DIR
    training tree the Isaac launcher gates on — so the helper can self-configure
    compile + workspace from it instead of asking the user. Returns None if the
    file is absent/unreadable."""
    ini = Path.home() / ".unitport_paths.ini"
    if not ini.exists():
        return None
    try:
        import configparser

        cp = configparser.ConfigParser()
        cp.read(ini, encoding="utf-8")
        if cp.has_option("Resources", "user_config_dir"):
            return (cp.get("Resources", "user_config_dir").strip() or None)
    except Exception:
        return None
    return None


# ---------------------------------------------------------------------------
# Device identity (persistent, non-secret)
# ---------------------------------------------------------------------------
def get_or_create_device_id() -> str:
    path = device_path()
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))["device_id"]
        except Exception:
            pass  # regenerate on corruption
    device_id = uuid.uuid4().hex
    _atomic_write(path, json.dumps({"device_id": device_id, "created_at": now_iso()}, indent=2))
    return device_id


# ---------------------------------------------------------------------------
# Helper token (SECRET — never printed/logged)
#
# Kept in the OS credential store when the machine has one (§15.11 / T5). Since
# §15 this token also unlocks every SSH credential the account has bound, so a
# plaintext file readable by anything running as the user is no longer a
# proportionate home for it. `token.json` remains the fallback for machines with
# no store, and existing files are migrated on first read.
# ---------------------------------------------------------------------------
TOKEN_KEY = "helper-token"


def token_backend() -> str:
    """Human-readable description of where the token actually lives, for
    `unitport status` / doctor. Never guesses — asks the store."""
    from . import secretstore

    return secretstore.describe()


def save_token(token: Dict[str, Any]) -> Path:
    from . import secretstore

    path = token_path()
    try:
        secretstore.set_json(TOKEN_KEY, token)
    except secretstore.StoreUnavailable:
        pass    # no store on this machine — fall through to the file
    else:
        # Stored AND read back (secretstore.set verifies). Remove any leftover
        # plaintext so there is exactly one copy, in the stronger place.
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass
        return path
    _atomic_write(path, json.dumps(token, indent=2), secret=True)
    if os.name != "nt":  # belt-and-suspenders if the file pre-existed
        os.chmod(path, stat.S_IRUSR | stat.S_IWUSR)
    return path


def load_token() -> Optional[Dict[str, Any]]:
    from . import secretstore

    try:
        tok = secretstore.get_json(TOKEN_KEY)
        if tok:
            return tok
    except secretstore.StoreUnavailable:
        tok = None
    except Exception as exc:  # noqa: BLE001 - a corrupt store entry is loud
        raise ConfigError(f"corrupt helper token in the OS credential store: {exc}") from exc

    path = token_path()
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ConfigError(f"corrupt token file {path}: {exc}") from exc
    # One-time migration: an existing plaintext token moves into the store the
    # first time we read it. save_token deletes the file only after a verified
    # read-back, so a failed migration leaves the user paired, not locked out.
    try:
        save_token(data)
    except Exception:  # noqa: BLE001 - migration is opportunistic, never fatal
        pass
    return data


def clear_token() -> None:
    from . import secretstore

    try:
        secretstore.delete(TOKEN_KEY)
    except Exception:  # noqa: BLE001
        pass
    path = token_path()
    if path.exists():
        path.unlink()
