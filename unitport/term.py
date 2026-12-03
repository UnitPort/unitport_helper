# -*- coding: utf-8 -*-
"""Tiny ANSI color helper (stdlib only — no colorama dependency).

The helper is headless, so the terminal IS the UI: success / warning / error /
highlight must be visually distinct or the output is unreadable (a real user
complaint). This module enables VT processing on Windows 10+ consoles and exposes
semantic printers that degrade to plain text when output is redirected, when
``NO_COLOR`` / ``UNITPORT_NO_COLOR`` is set, or when the console can't do ANSI.
"""

from __future__ import annotations

import os
import sys

_CODES = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "dim": "\033[2m",
    "red": "\033[91m",
    "green": "\033[92m",
    "yellow": "\033[93m",
    "blue": "\033[94m",
    "magenta": "\033[95m",
    "cyan": "\033[96m",
    "gray": "\033[90m",
}

_enabled = None  # tri-state: None = undetermined


def _enable_windows_vt() -> bool:
    """Turn on ENABLE_VIRTUAL_TERMINAL_PROCESSING for stdout+stderr (Win10+)."""
    if os.name != "nt":
        return True
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        ok = True
        for handle_id in (-11, -12):  # STD_OUTPUT_HANDLE, STD_ERROR_HANDLE
            handle = kernel32.GetStdHandle(handle_id)
            mode = ctypes.c_uint32()
            if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
                kernel32.SetConsoleMode(handle, mode.value | 0x0004)
            else:
                ok = False
        return ok
    except Exception:
        return False


def enabled() -> bool:
    global _enabled
    if _enabled is None:
        if os.environ.get("NO_COLOR") or os.environ.get("UNITPORT_NO_COLOR"):
            _enabled = False
        elif not hasattr(sys.stdout, "isatty") or not sys.stdout.isatty():
            _enabled = False
        else:
            _enabled = _enable_windows_vt()
    return _enabled


def paint(text: str, *styles: str) -> str:
    if not styles or not enabled():
        return text
    prefix = "".join(_CODES.get(s, "") for s in styles)
    return f"{prefix}{text}{_CODES['reset']}" if prefix else text


# --- inline colorizers (wrap a fragment) -----------------------------------
def hl(text: str) -> str:
    """Highlight — commands, links, values the eye should jump to."""
    return paint(text, "bold", "cyan")


def good(text: str) -> str:
    return paint(text, "green")


def bad(text: str) -> str:
    return paint(text, "red")


def warnc(text: str) -> str:
    return paint(text, "yellow")


def dim(text: str) -> str:
    return paint(text, "gray")


def head(text: str) -> str:
    return paint(text, "bold")


# --- semantic line printers -------------------------------------------------
def ok(msg: str) -> None:
    print(paint("  " + msg, "green"))


def warn(msg: str) -> None:
    print(paint("  " + msg, "yellow"))


def err(msg: str) -> None:
    print(paint("  " + msg, "red"), file=sys.stderr)


def info(msg: str) -> None:
    print("  " + msg)


def title(text: str) -> str:
    """Inline: bold-cyan title text (returns a string, does not print)."""
    return paint(text, "bold", "cyan")


# --- live progress line -----------------------------------------------------
# The daemon is headless, so a multi-minute transfer with no output is
# indistinguishable from a wedged one — that was a real user complaint about the
# SSH dispatch (tunnel + upload happened in total silence on this end while only
# the browser was told anything). `bar` renders ONE self-overwriting line; on a
# non-tty it degrades to nothing at all rather than spamming a log file with
# thousands of near-identical lines (call `info` for those checkpoints instead).
def bar(pct: float, label: str = "", width: int = 24) -> None:
    if not enabled():
        return
    try:
        pct = 0.0 if pct < 0 else (100.0 if pct > 100 else float(pct))
        filled = int(round(width * pct / 100.0))
        art = "█" * filled + "·" * (width - filled)
        line = f"  {art} {pct:5.1f}%  {label}"
        sys.stdout.write("\r" + paint(line, "cyan")[:400])
        sys.stdout.flush()
    except Exception:  # noqa: BLE001 - a cosmetic line must never break a transfer
        pass


def bar_done(label: str = "") -> None:
    """Close an open `bar` line so the next print starts on a fresh row."""
    if not enabled():
        return
    try:
        sys.stdout.write("\r" + " " * 100 + "\r")
        if label:
            print(paint("  " + label, "green"))
        sys.stdout.flush()
    except Exception:  # noqa: BLE001
        pass


# --- console encoding -------------------------------------------------------
# This daemon runs on whatever console the user has, and on a Chinese Windows
# install that is cp936. `print` of a line carrying an ellipsis, an arrow or a
# CJK character then raises UnicodeEncodeError — and the pump that mirrors
# training output swallowed it, so those lines simply VANISHED from the local
# terminal while the browser got them all. A dropped line is worse than a
# transliterated one: it makes the two ends disagree about what happened.
_stdout_ready = False


def setup_stdout() -> None:
    """Make stdout/stderr accept any text the far end can send (once, idempotent)."""
    global _stdout_ready
    if _stdout_ready:
        return
    _stdout_ready = True
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 - older/redirected streams: say() covers it
            pass


def say(line: str) -> None:
    """Print a line that MUST appear, whatever the console can encode."""
    try:
        print(line)
        return
    except UnicodeEncodeError:
        pass
    except Exception:  # noqa: BLE001 - closed stream; nothing to salvage
        return
    enc = getattr(sys.stdout, "encoding", None) or "ascii"
    try:
        print(line.encode(enc, "replace").decode(enc, "replace"))
    except Exception:  # noqa: BLE001
        pass
