# -*- coding: utf-8 -*-
"""The physics solver axis: one default, one escape, no free choice.

THE RULING (R-N1 / R-N2, 2026-09-06; supersedes A-R1). Inside the unchanged
``isaac_lab`` backend, **Newton (MuJoCo Warp) is the default solver for BOTH
asset formats**. A user-supplied MJCF is converted to USD and trained on Newton;
a user-supplied USD is accepted and trained on Newton too.

**PhysX is a limited escape hatch, not a second default.** It is retained for
exactly three reasons and carries no fixed duty in any pipeline stage:

  1. an escape for PhysX-only features (the mechanism for that is R-N4, and it
     is NOT built — see ``§5.3`` of ``knowledges/newton_to_fix.md``);
  2. a fallback while Newton is pre-GA inside Isaac Lab;
  3. the anchor for the baselines frozen in this repo and the desktop-era
     corpus, which were all produced on PhysX.

Taking it is a DECISION the canvas records (``robot.physx_escape``), never an
inference. Nothing derives PhysX from an asset format any more.

WHAT THE FORMAT AXIS MEANS NOW. It answers "which asset do we hold, and does it
need converting" — its original job. It stopped answering "which engine runs"
the moment both formats resolved to the same default. Two consequences that a
later reader must not undo:

  * There is no inverse. ``format_for_solver`` is DELETED, not remapped: with
    both formats mapping to ``newton`` an inverse cannot exist, and a function
    that answers anyway would hand a caller the wrong joint table while looking
    correct. Everything that needs the format now takes it as an argument,
    because the format is a fact about the run that somebody already resolved.
  * ``solver_for`` takes the format only so a URDF can still be refused by name.
    It is not a lookup dressed as a derivation.

WHY THIS FILE EXISTS AT ALL, AND WHY IT IS HERE. The rule has four consumers
that do not share an import root: the env-cfg emitter and the bundle finalizer
live under ``application/training/`` and ship inside the two training payloads;
``app.compile`` is web-only and never ships; ``canvas.html`` is another language
entirely. A payload carries ``application/`` and nothing else, so a module every
Python consumer can reach has to live exactly here. The browser's copy
(``curSolver()`` in ``canvas.html``) is the one unavoidable second
implementation and is held to the same shape by
``backend/tests/test_solver_parity_mirror.py`` — the ``rewardConflicts``
precedent.

URDF IS NOT A THIRD ANSWER. It is refused, loudly, naming both legal formats.
Isaac Lab spawns neither a URDF articulation on PhysX nor one on Newton, and a
silent fallback here is how a run trains against a robot nobody described.
"""

from __future__ import annotations

from typing import Iterable, Optional

__all__ = [
    "SOLVER_PHYSX", "SOLVER_NEWTON", "SOLVERS", "DEFAULT_SOLVER",
    "TRAINABLE_FORMATS", "SolverError",
    "solver_for", "solver_degraded", "is_solver", "solver_display_name", "assert_supported",
    "assert_bundle_runnable",
]

SOLVER_PHYSX = "physx"
SOLVER_NEWTON = "newton"

#: Every legal value of a bundle manifest's ``solver`` field. Ordered with the
#: DEFAULT first, which is the only ordering claim this tuple makes.
SOLVERS = (SOLVER_NEWTON, SOLVER_PHYSX)

#: R-N1. Both formats resolve here unless the canvas took the escape.
DEFAULT_SOLVER = SOLVER_NEWTON

#: The asset formats Isaac Lab can be made to train from. URDF is absent on
#: purpose and its absence is the refusal.
TRAINABLE_FORMATS = ("USD", "MJCF")

#: The Isaac Lab generation axis lives in ``isaac_lab_targets`` (IT-D1). It is
#: loaded here by package import, or from the sibling file when this module is
#: itself loaded by path (the helper daemon does that, outside any interpreter
#: that has the payload on ``sys.path``).
try:
    from application.training import isaac_lab_targets as _targets
except ImportError:  # loaded by path: fall back to the sibling file
    import importlib.util as _ilu
    import pathlib as _pl
    _tp = _pl.Path(__file__).with_name("isaac_lab_targets.py")
    _ts = _ilu.spec_from_file_location("_up_isaac_lab_targets", _tp)
    _targets = _ilu.module_from_spec(_ts)  # type: ignore[arg-type]
    _ts.loader.exec_module(_targets)  # type: ignore[union-attr]

_DISPLAY = {
    # The BAKED English label, and it is the FALLBACK, never the answer:
    # `resolve(id) || baked`, never the reverse (CLAUDE.md). A caller with a
    # vocabulary resolver must ask it first.
    SOLVER_PHYSX: "PhysX",
    SOLVER_NEWTON: "Newton",
}


class SolverError(ValueError):
    """The solver could not be derived. Never downgraded to a default.

    A wrong solver is not a degraded run — it is a policy trained against a
    different physics engine than the one the bundle claims, which exits 0.
    """


def is_solver(value: object) -> bool:
    return isinstance(value, str) and value in SOLVERS


def solver_for(fmt: Optional[str], *, physx_escape: bool = False,
               target: Optional[str] = None) -> str:
    """The solver this run uses.

    ``physx_escape`` is the canvas's own recorded decision (R-N2/R-N3), read
    from ``robot.physx_escape``. It is passed in rather than looked up here so
    that this module keeps no opinion about where a canvas stores things — and
    so that a caller who has not resolved the escape cannot accidentally get a
    PhysX run by omission: the default of the argument is the default of the
    product.

    The format is still required, and still only for one purpose: to refuse a
    format Isaac Lab cannot train from at all. Case is normalised because the
    value reaches here from three producers (the canvas ``active_override``,
    which is lower-case; the registry's ``available_formats``, which is
    upper-case; and ``RobotSpecRef``), and a case mismatch would look exactly
    like an unsupported format.
    """
    key = str(fmt or "").strip().upper()
    if not key:
        raise SolverError(
            "this canvas has no robot asset format, so there is nothing to "
            "train from. Pick a robot in the Robot node.")
    if key not in TRAINABLE_FORMATS:
        raise SolverError(
            f"asset format {key!r} cannot be trained from. Isaac Lab trains "
            f"from {' or '.join(TRAINABLE_FORMATS)}; {key!r} is neither, and "
            f"there is no fallback — a run started against the wrong model is "
            f"a policy trained on a robot nobody described.")
    chosen = SOLVER_PHYSX if physx_escape else DEFAULT_SOLVER
    # IT-D8: an engine the target generation does not have is replaced only
    # there (Isaac Lab 2.3 has PhysX alone); the caller reports it.
    if target is not None and chosen not in _targets.engines(target):
        chosen = SOLVER_PHYSX
    return chosen


def solver_degraded(fmt: Optional[str], *, physx_escape: bool = False,
                    target: Optional[str] = None) -> bool:
    """True when the target generation lacks the engine the canvas resolves to."""
    return (solver_for(fmt, physx_escape=physx_escape)
            != solver_for(fmt, physx_escape=physx_escape, target=target))


def solver_display_name(solver: Optional[str]) -> str:
    """The baked English label, for a caller with no vocabulary resolver.

    Falls back to the raw id in QUOTES rather than dressing it up: an id
    printed as if it were a name is its own defect (F1), and a value the
    vocabulary does not define is quoted, not renamed.
    """
    key = str(solver or "").strip().lower()
    return _DISPLAY.get(key) or f"{key!r}"


def assert_supported(solver: Optional[str], served: Iterable[str]) -> str:
    """A node's refusal: this bundle's solver against what this node serves.

    Refuses, never falls back. Same shape as the capability intersection the
    Run dialog already relies on — an asked-and-failed capability must not
    degrade to the optimistic set.
    """
    key = str(solver or "").strip().lower()
    have = sorted({str(s or "").strip().lower() for s in served if s})
    if key not in SOLVERS:
        raise SolverError(
            f"the bundle declares solver {key!r}, which is not a solver this "
            f"platform knows ({list(SOLVERS)}). Refusing to start.")
    if key not in have:
        raise SolverError(
            f"this machine cannot run a {solver_display_name(key)} bundle: it "
            f"serves {have or '[nothing]'}. Refusing to start rather than "
            f"substituting a different physics engine.")
    return key


def bundle_target(manifest: "dict") -> Optional[str]:
    """The generation a bundle/spec/manifest was compiled for, or None if absent."""
    m = manifest or {}
    raw = ((m.get("extra") or {}).get("isaac_lab_target")
           or m.get("isaac_lab_target") or "")
    return _targets.normalize(raw, default=None) if str(raw).strip() else None


def assert_bundle_runnable(manifest: "dict", *,
                           served_solvers: Iterable[str],
                           served_target: Optional[str] = None) -> None:
    """The node's pre-flight: can THIS machine run THIS bundle, as built?

    Called by the agent and the helper before a training process starts, so the
    two cannot hold two opinions about the same bundle (IT-D1, IT-D11).

    ``served_target`` is the generation the node MEASURED (or the user
    declared). Absence is not a mismatch: a node that could not tell is reported
    by the caller, never treated as a disagreement. A KNOWN disagreement is
    refused, because a configuration written in one generation's vocabulary
    fails on import in the other, after the machine was reserved.
    """
    want = bundle_target(manifest)
    have = (_targets.normalize(served_target, default=None)
            if str(served_target or "").strip() else None)
    if want and have and want != have:
        raise SolverError(
            f"this run was compiled for {_targets.display(want)} and this "
            f"machine runs {_targets.display(have)}. Refusing to start: start "
            f"the run again so it is compiled for {_targets.display(have)}.")

    declared = str((manifest or {}).get("solver") or "").strip().lower()
    if declared:
        assert_supported(declared, served_solvers)
        gen = want or have
        if gen and declared not in _targets.engines(gen):
            raise SolverError(
                f"{solver_display_name(declared)} does not exist on "
                f"{_targets.display(gen)}. Refusing to start.")
