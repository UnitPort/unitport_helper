# -*- coding: utf-8 -*-
"""Local confirmation — the person at this terminal allows what the cloud asks
this machine to execute (audit 2026-10-27 SEC-06, user ruling: option A).

The relay checks that both ends of the link belong to the same account, and the
bundle's ``owner_uid`` is written by the sender. So a stolen session token, or a
script injected into the page, could otherwise dispatch a bundle that runs here
— on the user's own computer, outside any container — with nobody at the
keyboard. Cloud-side signing does not close that: whoever holds the session can
get the compile service to sign whatever the user-code gate admits.

So every dispatch, and every change to which programs this helper launches, is
put to the person at the terminal first. Only ``y`` / ``yes`` typed AFTER the
question appeared allows it; anything else, no answer within
``CONFIRM_TIMEOUT_S``, a dropped link, or a helper that has no terminal to ask
on, is a refusal. There is deliberately no setting that skips the question: a
setting the cloud can reach would reopen the hole, and one it cannot is a file
an attacker who can already run code here does not need.
"""

from __future__ import annotations

import asyncio
import queue
import sys
import threading
from typing import Iterable, Optional, Tuple

from .errors import SecurityError

CONFIRM_TIMEOUT_S = 180.0
_POLL_S = 0.2


class ConfirmRefused(SecurityError):
    """The dispatch or change was not allowed on this machine."""


class _Console:
    """One stdin reader for the life of the daemon. A reader per question would
    outlive a question that timed out and swallow the answer to the next one."""

    def __init__(self) -> None:
        self.lines: "queue.Queue[str]" = queue.Queue()
        self.thread: Optional[threading.Thread] = None
        self.eof = False

    def available(self) -> bool:
        stdin = sys.stdin
        try:
            tty = bool(stdin is not None and stdin.isatty())
        except Exception:  # noqa: BLE001 - a closed or odd stdin is "no terminal"
            tty = False
        return tty and not self.eof

    def start(self) -> None:
        if self.thread is None:
            self.thread = threading.Thread(target=self._read, name="unitport-confirm", daemon=True)
            self.thread.start()

    def _read(self) -> None:
        while True:
            try:
                line = sys.stdin.readline()
            except Exception:  # noqa: BLE001
                line = ""
            if not line:
                self.eof = True
                return
            self.lines.put(line)

    def drain(self) -> None:
        while True:
            try:
                self.lines.get_nowait()
            except queue.Empty:
                return


_console = _Console()
_busy = False


def _print(text: str) -> None:
    try:
        print(text, flush=True)
    except Exception:  # noqa: BLE001 - console quirks must not turn into an allow
        pass


async def ask(title: str, rows: Iterable[Tuple[str, str]], warning: str,
              timeout: float = CONFIRM_TIMEOUT_S) -> None:
    """Return when the person at the terminal typed ``y``; raise ``ConfirmRefused``
    otherwise. ``rows`` are (label, value) pairs describing the request."""
    global _busy
    if not _console.available():
        raise ConfirmRefused(
            "this helper is not running in a terminal, so it cannot ask you to allow this. "
            "Start it in a terminal window with `unitport up`, then try again.")
    if _busy:
        raise ConfirmRefused("another request is already waiting for your answer in the helper "
                             "window. Answer that one first, then try again.")
    _busy = True
    try:
        _console.start()
        _console.drain()   # only an answer typed after the question counts
        from . import term as _t

        lines = ["", _t.warnc("  UnitPort asks: " + title)]
        width = max([len(k) for k, _ in rows] or [0])
        for k, v in rows:
            lines.append("    " + k.ljust(width) + "  " + _t.hl(str(v)))
        lines.append("  " + warning)
        lines.append(_t.warnc("  Allow? Type y and press Enter. Anything else refuses "
                              "(%d s)." % int(timeout)))
        _print("\a" + "\n".join(lines))
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        while True:
            try:
                answer = _console.lines.get_nowait()
            except queue.Empty:
                if _console.eof:
                    raise ConfirmRefused("the helper window stopped accepting input — not allowed.")
                if loop.time() >= deadline:
                    _print(_t.bad("  No answer in %d s — refused." % int(timeout)))
                    raise ConfirmRefused(
                        "nobody allowed this on your machine within %d s, so it was not done. "
                        "Try again and type y in the UnitPort helper window." % int(timeout))
                await asyncio.sleep(_POLL_S)
                continue
            if answer.strip().lower() in ("y", "yes"):
                _print(_t.good("  Allowed."))
                return
            _print(_t.bad("  Refused."))
            raise ConfirmRefused("refused on your machine, so it was not done.")
    except asyncio.CancelledError:
        _print("  (the request was withdrawn — nothing was done)")
        raise
    finally:
        _busy = False
