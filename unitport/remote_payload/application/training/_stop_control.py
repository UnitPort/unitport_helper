# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0

"""Cooperative stop for a running trainer (web ruling D2, tier 1).

WHY THIS EXISTS
Stopping a training run used to mean killing the process. RSL-RL saves a
checkpoint every ``save_interval`` iterations (default 100), so a run stopped at
iteration 40 lost all 40 — and the user got a "stop" that silently threw away
the work they were stopping to keep. This module is what lets the trainer save
at the iteration it is actually on, and then exit cleanly.

WHY A FILE AND A FLAG, NOT A SIGNAL
``OnPolicyRunner.learn()`` is a blocking loop. A signal handler fires wherever
the interpreter happens to be, which for a torch training step is nowhere safe
to serialize state from. The environment wrapper's ``step()``, by contrast, runs
on the main thread between two iterations — the one place where saving is
ordinary rather than delicate. So a background thread watches for a file and
sets a bool; ``step()`` reads the bool (free) and raises.

WHY BaseException AND NOT Exception
This was the difference between a mechanism that works and one that only looks
like it does. The rollout paths in this project and in rsl_rl are dotted with
broad ``except Exception:`` blocks around observation reads and optional
features. A stop request that derived from ``Exception`` would be swallowed by
whichever one it happened to pass through — silently, with no log line, and no
test could reasonably notice. Deriving from ``BaseException`` puts it in the
same category as ``KeyboardInterrupt``, which is exactly what it is: a request
from outside to wind up now.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Dict, Optional

#: How often the watcher looks. The file is written by the agent at the moment
#: a user presses Stop, and one second of latency is invisible next to an
#: iteration that takes tens of seconds.
POLL_INTERVAL_S = 1.0

_state: Dict[str, Any] = {"requested": False, "reason": None, "mode": None, "at": None}
_watcher: Optional[threading.Thread] = None


class UnitPortStopRequested(BaseException):
    """Raised at a step boundary when the control plane asked this run to stop.

    BaseException on purpose — see this module's docstring. If you ever find
    yourself changing this to Exception to make something else catch it, the
    thing to change is that other catch.
    """

    def __init__(self, reason: str = "user_stop", mode: str = "checkpoint") -> None:
        self.reason = reason
        self.mode = mode
        super().__init__(f"stop requested (reason={reason}, mode={mode})")


def stop_file_path() -> Optional[str]:
    """The path the agent writes. Absent when training was not launched by the
    agent — a desktop run has nothing watching it and needs nothing to."""
    return os.environ.get("UNITPORT_STOP_FILE") or None


def start_watcher() -> bool:
    """Begin watching, if there is anything to watch. Idempotent.

    Returns False when no stop file is configured, which is the normal case for
    a local desktop run and is not an error.
    """
    global _watcher
    path = stop_file_path()
    if not path:
        return False
    if _watcher is not None and _watcher.is_alive():
        return True

    def _loop() -> None:
        while not _state["requested"]:
            try:
                if os.path.exists(path):
                    try:
                        with open(path, "r", encoding="utf-8") as fh:
                            payload = json.load(fh)
                    except (OSError, ValueError):
                        # The file exists but is unreadable or half-written. A
                        # stop request that we can SEE but cannot parse is still
                        # a stop request — refusing to act on it because a field
                        # is missing would be the worst possible reading.
                        payload = {}
                    _state.update(
                        requested=True,
                        reason=str(payload.get("reason") or "user_stop"),
                        mode=str(payload.get("mode") or "checkpoint"),
                        at=time.time(),
                    )
                    print(
                        f"[UnitPort][STOP] request seen ({_state['reason']}); "
                        "will save and exit at the next iteration boundary",
                        flush=True,
                    )
                    return
            except Exception:  # noqa: BLE001 - the watcher must never kill the run
                pass
            time.sleep(POLL_INTERVAL_S)

    _watcher = threading.Thread(target=_loop, name="unitport-stop-watcher", daemon=True)
    _watcher.start()
    return True


def stop_requested() -> bool:
    return bool(_state["requested"])


def raise_if_requested() -> None:
    """Called from a wrapper's ``step()``. Cheap by design: one dict read per
    environment step, with the filesystem work confined to the watcher thread."""
    if _state["requested"]:
        raise UnitPortStopRequested(
            reason=str(_state["reason"] or "user_stop"),
            mode=str(_state["mode"] or "checkpoint"),
        )


def details() -> Dict[str, Any]:
    return dict(_state)
