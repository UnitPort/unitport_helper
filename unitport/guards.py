# -*- coding: utf-8 -*-
"""Pure decision functions for the two failure classes that produce a
NORMAL-LOOKING WRONG RESULT rather than an error.

Both functions here are deliberately pure: no IO, no helper context, no config.
They take facts and return a verdict. That is the whole point — these rules have
to be enforceable from more than one place (the helper today; the launcher or the
desktop runner tomorrow), and the only way two call sites can be guaranteed to
agree is if they run the SAME function rather than two readings of the same prose.

Copy this module, do not re-derive it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Sequence


@dataclass
class Verdict:
    ok: bool
    code: str = ""
    message: str = ""
    evidence: List[str] = field(default_factory=list)

    def __bool__(self) -> bool:      # `if verdict:` reads naturally
        return self.ok


# ---------------------------------------------------------------------------
# 1. AMP: the env-cfg half and the launcher half must agree
# ---------------------------------------------------------------------------
# Measured 2026-08-09 on real hardware: an AMP canvas dispatched without
# `--unitport_algorithm AMP_PPO` trains to completion as plain PPO — exit 0,
# normal duration, plausible metrics, no error. The env-cfg half compiles the AMP
# terms correctly; the launcher half is simply never switched on. Two halves of
# one configuration, neither validating the other.
#
# These markers are what the AMP env-cfg compiler emits. They are matched as
# SOURCE TEXT because that is what the dispatcher has in hand at the moment it
# must decide — before Isaac boots, before anything is uploaded.
_AMP_ENV_CFG_MARKERS = (
    "reset_from_reference_motion",   # the RSI event term (needs a launcher-built pool)
    "amp_obs",                       # AMP observation group / terms
    "AMP_PPO",                       # algorithm stamped into the generated cfg
)


def _argv_value(argv: Sequence[str], flag: str) -> Optional[str]:
    for i, tok in enumerate(argv):
        if tok == flag:
            return argv[i + 1] if i + 1 < len(argv) else ""
        if tok.startswith(flag + "="):
            return tok.split("=", 1)[1]
    return None


def amp_markers_in_env_cfg(env_cfg_source: str) -> List[str]:
    """Which AMP features the compiled env-cfg actually contains."""
    src = env_cfg_source or ""
    return [m for m in _AMP_ENV_CFG_MARKERS if re.search(re.escape(m), src)]


def check_amp_consistency(env_cfg_source: str, argv: Sequence[str]) -> Verdict:
    """Refuse the two ways an AMP run can silently become something else.

    (a) The env-cfg carries AMP features but the argv leaves the launcher on its
        PPO default -> the run trains the wrong algorithm and reports success.
    (b) The argv selects AMP_PPO but hands over an empty obs-field list -> the
        launcher aborts (exit 4) tens of seconds into an Isaac boot, on a remote
        machine, for a reason that was knowable before we uploaded anything.

    Pure: give it the compiled source text and the argv, get a verdict.
    """
    markers = amp_markers_in_env_cfg(env_cfg_source)
    algorithm = _argv_value(argv, "--unitport_algorithm") or "PPO"

    if markers and algorithm != "AMP_PPO":
        return Verdict(
            ok=False,
            code="amp_env_cfg_but_ppo_argv",
            message=(
                "this canvas compiled an AMP environment but the training command "
                f"selects {algorithm!r}. The launcher would run plain PPO and finish "
                "with exit 0 — a normal-looking result from the wrong algorithm. "
                "Pass --unitport_algorithm AMP_PPO with the rest of the AMP arguments."
            ),
            evidence=[f"env-cfg contains {m!r}" for m in markers]
                     + [f"--unitport_algorithm={algorithm}"],
        )

    if algorithm == "AMP_PPO":
        fields = _argv_value(argv, "--unitport_amp_obs_fields")
        terms = [t for t in (fields or "").split(",") if t.strip()]
        if not terms:
            return Verdict(
                ok=False,
                code="amp_obs_fields_empty",
                message=(
                    "AMP_PPO was selected but --unitport_amp_obs_fields is empty. "
                    "The launcher cannot resolve a default itself (it has no access to "
                    "the registry), so it would abort after booting Isaac. Resolve the "
                    "observation template before dispatch."
                ),
                evidence=[f"--unitport_amp_obs_fields={fields!r}"],
            )

    return Verdict(ok=True, code="ok", evidence=[f"algorithm={algorithm}", f"markers={markers}"])


# ---------------------------------------------------------------------------
# 2. Orphan cleanup: deleting a live run's data is not symmetric with leaking
# ---------------------------------------------------------------------------
# A remote run is detached on purpose and can legitimately last for days, so
# "old" is not evidence of death. And a liveness probe can fail for reasons that
# have nothing to do with the run: SSH blip, tmux missing, command timeout.
#
# The two mistakes cost different amounts. Leaving an orphan directory wastes
# disk on a machine we do not own. Deleting a running job's motion clips
# destroys work the user is paying for, mid-flight. So the rule is asymmetric:
# deletion requires POSITIVE evidence of death; anything else means keep.
LIVENESS_ALIVE = "alive"          # `tmux has-session` succeeded
LIVENESS_DEAD = "dead"            # tmux answered, definitively: no such session
LIVENESS_UNKNOWN = "unknown"      # probe failed / timed out / tmux absent / parse error


def should_reap(liveness: str, age_seconds: float, min_age_seconds: float = 86400.0) -> Verdict:
    """May we delete this run's transient payload (_motions / _payload)?

    `liveness` MUST come from `tmux has-session -t unitport-<run_id>` on the
    TRAINING machine. A local pid check is the wrong signal entirely: the process
    lives on the remote, so every run would look dead from here.
    """
    if liveness == LIVENESS_ALIVE:
        return Verdict(False, "alive", "the run's tmux session is still there")
    if liveness != LIVENESS_DEAD:
        # fail-closed: "we could not tell" is never "it is gone"
        return Verdict(
            False, "liveness_unknown",
            "could not establish whether the run is alive; refusing to delete. "
            "An orphaned directory is cheaper than deleting a live run's clips.",
            evidence=[f"liveness={liveness!r}"],
        )
    if age_seconds < min_age_seconds:
        # secondary condition only — never the primary one
        return Verdict(False, "too_recent",
                       f"session is gone but the directory is only {int(age_seconds)}s old",
                       evidence=[f"min_age={int(min_age_seconds)}s"])
    return Verdict(True, "reap", "no tmux session and past the age threshold",
                   evidence=[f"age={int(age_seconds)}s"])
