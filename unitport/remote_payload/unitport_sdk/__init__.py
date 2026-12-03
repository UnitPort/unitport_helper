# unitport_sdk — MINIMAL, PyQt-FREE shim for the web compile chain.
#
# The real desktop unitport_sdk pulls in PyQt6 (QtCore in sys.py/logger.py, and
# a whole canvas/compiler widget SDK via its __init__ re-exports). None of that
# is needed to COMPILE a canvas → env-cfg. This shim provides exactly the
# non-UI surface the vendored compile closure imports:
#   Paths, read_data, DataManager, push_data, log_debug/info/warning/error/success
#
# PROVISIONAL: this is the minimal-registry-closure path (see _vendor/README and
# web_export_chain_plan.md §P-D). The final target wires the full desktop
# RegistryHub across all domains — this shim is a stepping stone, NOT the finish.
#
# Fidelity note: read_data returns the parsed JSON dict, identical to
# DataManager.read on the same file, so compile output stays byte-identical as
# long as the data files match desktop (they are byte-copies under
# unitport_core/registers/data).

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Optional

_log = logging.getLogger("unitport.compile")


# --- logging shims (desktop routes to a Qt log widget; here: stdlib logging) ---
def _fmt(args):
    return " ".join(str(a) for a in args)

def log_debug(*args, **kw):   _log.debug(_fmt(args))
def log_info(*args, **kw):    _log.info(_fmt(args))
def log_warning(*args, **kw): _log.warning(_fmt(args))
def log_error(*args, **kw):   _log.error(_fmt(args))
def log_success(*args, **kw): _log.info(_fmt(args))


# --- Paths: PyQt-free directory config -------------------------------------
# Class attributes are DEFAULTS; app.compile.configure_paths() re-points them at
# the caller's workspace + the web registry snapshot before any registry load.
class Paths:
    # UNSET SENTINELS, not a machine's layout. These were absolute paths into a
    # retired sibling project. That shipped its location in everything built from
    # this module -- the compile image and the `unitport` wheel on users' GPU
    # hosts alike -- and made every probe of APP_ROOT fail off that one machine,
    # for a reason that read like a missing file. `configure_paths()` re-points
    # what it can per request; anything still holding a sentinel was never
    # configured, and `is_configured()` is how a caller asks instead of
    # stat()-ing a path that was never real here.
    _UNSET: Path = Path("__UNITPORT_PATH_NOT_CONFIGURED__")
    SRC_ROOT: Path = _UNSET
    PROJECT_ROOT: Path = _UNSET
    APP_ROOT: Path = _UNSET
    ASSETS_DIR: Path = _UNSET
    # REGISTERS_DIR points at the WEB registry snapshot by default so the web
    # backend reads its own vendored data/ (byte-copies of desktop's seed).
    REGISTERS_DIR: Path = Path(__file__).resolve().parents[4] / "unitport_core" / "registers"
    RUNTIME_DIR: Path = _UNSET
    CUSTOM_MODS_DIR: Path = _UNSET
    FACTORY_BUILD_DIR: Path = _UNSET
    USER_CONFIG_DIR_UNSET: Path = Path("__USER_CONFIG_DIR_NOT_CONFIGURED__")
    USER_CONFIG_DIR: Path = USER_CONFIG_DIR_UNSET

    @classmethod
    def is_user_config_dir_set(cls) -> bool:
        return cls.USER_CONFIG_DIR != cls.USER_CONFIG_DIR_UNSET

    @classmethod
    def is_configured(cls, name: str) -> bool:
        """Has `name` been pointed at a real location?

        The honest question to ask before probing one of these. A sentinel
        answers False; a path that simply does not exist on this machine answers
        True and lets the caller report the real problem."""
        return getattr(cls, name, cls._UNSET) != cls._UNSET

    @classmethod
    def require_user_config_dir(cls) -> Path:
        if not cls.is_user_config_dir_set():
            raise RuntimeError("Paths.USER_CONFIG_DIR is not configured (compile shim).")
        return cls.USER_CONFIG_DIR


def _read_json(path) -> Any:
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8"))


class DataManager:
    """Read-only stand-in for the desktop DataManager (compile never writes)."""

    @classmethod
    def read(cls, path, *, format: Optional[str] = None) -> Any:
        return cls.load(path, format=format)

    @classmethod
    def load(cls, path, *, format: Optional[str] = None) -> Any:
        return _read_json(path)

    @classmethod
    def get(cls, path, key=None, default=None, *, format: Optional[str] = None) -> Any:
        data = _read_json(path)
        if key is None:
            return data
        return data.get(key, default) if isinstance(data, dict) else default

    @classmethod
    def write(cls, *a, **k) -> bool:   # compile is read-only
        return True

    @classmethod
    def update(cls, *a, **k) -> bool:
        return True


def read_data(path, *, format: Optional[str] = None) -> Any:
    return DataManager.read(path, format=format)


def load_data(path, *, format: Optional[str] = None) -> Any:
    return DataManager.load(path, format=format)


def save_data(*a, **k) -> bool:      # read-only compile: no persistence
    return True


def push_data(rel_path, value, *, channel: str = "local", format: Optional[str] = None, **kw) -> bool:
    return True  # read-only compile: no persistence


# --- Task machinery stubs ---------------------------------------------------
# robot_assets discovery spawns a subprocess via the TasksManager. Compile never
# triggers discovery (robot data is already baked in the registry), so inert
# stand-ins suffice; they exist only so module-level imports resolve.
class Task:
    """Inert stand-in for the SDK Task base (discovery/runtime tasks)."""
    def __init__(self, *a, **k): pass


class _NoopTasksManager:
    def submit(self, *a, **k): return None
    def __getattr__(self, _name):
        def _noop(*a, **k): return None
        return _noop


_TASKS = _NoopTasksManager()


def get_tasks_manager():
    return _TASKS


__all__ = [
    "Paths", "DataManager", "read_data", "load_data", "save_data", "push_data",
    "Task", "get_tasks_manager",
    "log_debug", "log_info", "log_warning", "log_error", "log_success",
]
