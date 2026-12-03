# -*- coding: utf-8 -*-
"""OS credential store for the helper token (§15.11 / T5).

The helper token is no longer just "a way to talk to the relay": since §15 it
also unlocks **every SSH credential the account has bound**, because any paired
device may fetch them from `/compute/targets/{id}/secret`. A plaintext
`token.json` — chmod 600 on POSIX, no ACL at all on Windows — is no longer a
proportionate place to keep that. Anything running as the user can read the file
and then walk the user's whole server fleet.

So: keep it where the operating system keeps secrets.

    Windows   Credential Manager   (advapi32 CredRead/Write/Delete via ctypes)
    macOS     Keychain             (`security` CLI)
    Linux     Secret Service       (`secret-tool`, i.e. libsecret)

Deliberately no third-party dependency: `keyring` would pull a dependency tree
onto a machine whose whole point is to stay light (LH-D1), and the three
platform facilities are a few lines each. Deliberately no hand-rolled file
encryption either — a key stored next to the ciphertext protects nobody, and
that is exactly the fake the spec warns against.

When no store is available (headless Linux with no keyring daemon, a stripped
container), we fall back to the previous file and SAY SO — a silent downgrade
would be worse than the honest one, because the user would believe in a
protection they do not have.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from typing import Optional

SERVICE = "UnitPort"          # Keychain / Secret Service service name
_WIN_TARGET = "UnitPort:{name}"   # Credential Manager target name
# Windows CredentialBlob caps at 2560 bytes (5*512). Our token is a few hundred,
# but a future longer token must degrade to the file rather than be truncated.
_WIN_MAX_BLOB = 2560

FORCE_ENV = "UNITPORT_SECRET_BACKEND"   # "file" pins the fallback (tests, CI)


class StoreUnavailable(Exception):
    """No OS credential store on this machine — the caller falls back to a file."""


# ---------------------------------------------------------------------------
# Backend selection
# ---------------------------------------------------------------------------
def backend() -> str:
    """'windows' | 'macos' | 'secret-service' | 'file'."""
    forced = (os.environ.get(FORCE_ENV) or "").strip().lower()
    if forced in ("file", "windows", "macos", "secret-service"):
        return forced
    if sys.platform.startswith("win"):
        return "windows" if _win_available() else "file"
    if sys.platform == "darwin":
        return "macos" if _which("security") else "file"
    return "secret-service" if _which("secret-tool") else "file"


def describe() -> str:
    return {
        "windows": "Windows Credential Manager",
        "macos": "macOS Keychain",
        "secret-service": "Linux Secret Service (libsecret)",
        "file": "a chmod-600 file (no OS credential store found on this machine)",
    }[backend()]


def _which(exe: str) -> Optional[str]:
    from shutil import which

    return which(exe)


# ---------------------------------------------------------------------------
# Public API — values are opaque strings (we store the token JSON)
# ---------------------------------------------------------------------------
def get(name: str) -> Optional[str]:
    b = backend()
    if b == "file":
        raise StoreUnavailable(describe())
    try:
        if b == "windows":
            return _win_get(name)
        if b == "macos":
            return _mac_get(name)
        return _ss_get(name)
    except StoreUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001 - a flaky store must not brick the helper
        raise StoreUnavailable(f"{describe()} read failed: {exc}") from exc


def set(name: str, value: str) -> None:  # noqa: A001 - mirrors the store verb
    b = backend()
    if b == "file":
        raise StoreUnavailable(describe())
    try:
        if b == "windows":
            _win_set(name, value)
        elif b == "macos":
            _mac_set(name, value)
        else:
            _ss_set(name, value)
    except StoreUnavailable:
        raise
    except Exception as exc:  # noqa: BLE001
        raise StoreUnavailable(f"{describe()} write failed: {exc}") from exc
    # Read back before trusting it: the caller deletes the old plaintext file on
    # the strength of this, and a write we cannot verify must not license that.
    if get(name) != value:
        raise StoreUnavailable(f"{describe()} did not return what we wrote")


def delete(name: str) -> None:
    b = backend()
    if b == "file":
        return
    try:
        if b == "windows":
            _win_delete(name)
        elif b == "macos":
            _mac_delete(name)
        else:
            _ss_delete(name)
    except Exception:  # noqa: BLE001 - already-absent is success
        pass


# ---------------------------------------------------------------------------
# Windows — Credential Manager via advapi32
# ---------------------------------------------------------------------------
def _win_available() -> bool:
    try:
        import ctypes

        ctypes.WinDLL("advapi32")
        return True
    except Exception:  # noqa: BLE001
        return False


def _win_structs():
    import ctypes
    from ctypes import wintypes

    class CREDENTIAL(ctypes.Structure):
        _fields_ = [
            ("Flags", wintypes.DWORD),
            ("Type", wintypes.DWORD),
            ("TargetName", wintypes.LPWSTR),
            ("Comment", wintypes.LPWSTR),
            ("LastWritten", wintypes.FILETIME),
            ("CredentialBlobSize", wintypes.DWORD),
            ("CredentialBlob", ctypes.POINTER(ctypes.c_char)),
            ("Persist", wintypes.DWORD),
            ("AttributeCount", wintypes.DWORD),
            ("Attributes", ctypes.c_void_p),
            ("TargetAlias", wintypes.LPWSTR),
            ("UserName", wintypes.LPWSTR),
        ]

    advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)
    advapi32.CredReadW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                   ctypes.POINTER(ctypes.POINTER(CREDENTIAL))]
    advapi32.CredReadW.restype = wintypes.BOOL
    advapi32.CredWriteW.argtypes = [ctypes.POINTER(CREDENTIAL), wintypes.DWORD]
    advapi32.CredWriteW.restype = wintypes.BOOL
    advapi32.CredDeleteW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD]
    advapi32.CredDeleteW.restype = wintypes.BOOL
    advapi32.CredFree.argtypes = [ctypes.c_void_p]
    advapi32.CredFree.restype = None
    return ctypes, CREDENTIAL, advapi32


_CRED_TYPE_GENERIC = 1
_CRED_PERSIST_LOCAL_MACHINE = 2
_ERROR_NOT_FOUND = 1168


def _win_get(name: str) -> Optional[str]:
    ctypes, CREDENTIAL, advapi32 = _win_structs()
    ptr = ctypes.POINTER(CREDENTIAL)()
    ok = advapi32.CredReadW(_WIN_TARGET.format(name=name), _CRED_TYPE_GENERIC, 0, ctypes.byref(ptr))
    if not ok:
        err = ctypes.get_last_error()
        if err == _ERROR_NOT_FOUND:
            return None
        raise OSError(f"CredReadW failed ({err})")
    try:
        cred = ptr.contents
        blob = ctypes.string_at(cred.CredentialBlob, cred.CredentialBlobSize)
        return blob.decode("utf-16-le")
    finally:
        advapi32.CredFree(ptr)


def _win_set(name: str, value: str) -> None:
    ctypes, CREDENTIAL, advapi32 = _win_structs()
    blob = value.encode("utf-16-le")
    if len(blob) > _WIN_MAX_BLOB:
        raise StoreUnavailable("the token is too large for Credential Manager")
    cred = CREDENTIAL()
    cred.Flags = 0
    cred.Type = _CRED_TYPE_GENERIC
    cred.TargetName = _WIN_TARGET.format(name=name)
    cred.Comment = "UnitPort local helper"
    cred.CredentialBlobSize = len(blob)
    cred.CredentialBlob = ctypes.cast(ctypes.create_string_buffer(blob, len(blob)),
                                      ctypes.POINTER(ctypes.c_char))
    cred.Persist = _CRED_PERSIST_LOCAL_MACHINE
    cred.AttributeCount = 0
    cred.Attributes = None
    cred.TargetAlias = None
    cred.UserName = SERVICE
    if not advapi32.CredWriteW(ctypes.byref(cred), 0):
        raise OSError(f"CredWriteW failed ({ctypes.get_last_error()})")


def _win_delete(name: str) -> None:
    ctypes, _CRED, advapi32 = _win_structs()
    advapi32.CredDeleteW(_WIN_TARGET.format(name=name), _CRED_TYPE_GENERIC, 0)


# ---------------------------------------------------------------------------
# macOS — Keychain via the `security` CLI
# ---------------------------------------------------------------------------
def _run(cmd, stdin: Optional[str] = None) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, input=stdin, capture_output=True, text=True, check=False)


def _mac_get(name: str) -> Optional[str]:
    p = _run(["security", "find-generic-password", "-s", SERVICE, "-a", name, "-w"])
    if p.returncode != 0:
        return None
    return p.stdout.rstrip("\n")


def _mac_set(name: str, value: str) -> None:
    # -U updates in place; the value goes as an argument because `security` has
    # no stdin form. It is visible to `ps` for an instant on a single-user
    # machine — the Keychain itself is still the durable store, which is the
    # property we are buying.
    p = _run(["security", "add-generic-password", "-U", "-s", SERVICE, "-a", name, "-w", value])
    if p.returncode != 0:
        raise OSError(p.stderr.strip() or "security add-generic-password failed")


def _mac_delete(name: str) -> None:
    _run(["security", "delete-generic-password", "-s", SERVICE, "-a", name])


# ---------------------------------------------------------------------------
# Linux — Secret Service via `secret-tool`
# ---------------------------------------------------------------------------
def _ss_get(name: str) -> Optional[str]:
    p = _run(["secret-tool", "lookup", "service", SERVICE, "account", name])
    if p.returncode != 0 or not p.stdout:
        return None
    return p.stdout.rstrip("\n")


def _ss_set(name: str, value: str) -> None:
    p = _run(
        ["secret-tool", "store", "--label=UnitPort local helper", "service", SERVICE, "account", name],
        stdin=value,
    )
    if p.returncode != 0:
        raise OSError(p.stderr.strip() or "secret-tool store failed")


def _ss_delete(name: str) -> None:
    _run(["secret-tool", "clear", "service", SERVICE, "account", name])


# ---------------------------------------------------------------------------
# JSON convenience (the token is a dict)
# ---------------------------------------------------------------------------
def get_json(name: str):
    raw = get(name)
    if raw is None:
        return None
    return json.loads(raw)


def set_json(name: str, obj) -> None:
    set(name, json.dumps(obj, separators=(",", ":")))
