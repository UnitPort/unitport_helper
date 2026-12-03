# -*- coding: utf-8 -*-
"""What each DISPATCH LANE of this daemon can fill, and what it stages to do it.

A "lane" is where the run is sent, not what runs it:

    helper  -- this machine's own GPU
    docker  -- a server the user registered, reached by SSH from here
               (native or containerised THERE; ``shape["runtime"]`` is that,
               and it is a different question from the lane)

The ids are the PAGE's target ids on purpose. The alternative — ``local``/``ssh``
here and ``helper``/``docker`` there — buys nothing and costs a translation table
between three vocabularies, which is a third place to drift. The parity guard
compares SETS (``backend/tests/test_target_fills_parity.py``), so identical ids
make that comparison an identity rather than a mapping.

WHY A TABLE AT ALL. ``capabilities.py`` has declared ``launch.fills`` since W1-6
and nothing ever read it back: the page mirrored it by hand and the runner
decided the same question a second time with ``if remote: raise``. The two
disagreed for months with 371 helper tests and 67 backend tests green — the
custom-server row claimed ``robot_usd`` and ``checkpoint`` while ``_launch_args``
refused both by name. A declaration only means something if the code that
answers the question reads it, which is why ``FILLS`` is here, why
``capabilities`` is built FROM it, and why ``test_ssh_lane_fills_are_behaviour``
calls ``_launch_args`` once per declared name instead of comparing two literals.

Module-level LITERALS, no imports beyond typing: a test AST-parses this file
without importing the package, the same way the agent's ``subs`` table is read.
"""

from __future__ import annotations

from typing import Dict, Tuple

# The page's target ids. `unitport` (the platform GPU) is not a lane of THIS
# daemon — it is another machine entirely — so it is absent rather than empty.
LANE_LOCAL = "helper"
LANE_SSH = "docker"

# `motions_local` is a SEPARATE name from `motions`, and only these two lanes
# have it. A `helper://` clip is a file on the user's own computer resolved
# against roots only this daemon knows; the platform can be granted a read for a
# `storage://` object and never for one of those. Collapsing them into one name
# is how a canvas passes the Run dialog and is refused on the node.
# Training receives a finished USD from user Storage. MJCF conversion belongs
# to asset preparation before dispatch, so it is not a training launch ability.
# `checkpoint_storage` is the same split one input over: `checkpoint` is a seed on
# this machine (run: / helper:// / export:), `checkpoint_storage` one a library
# bundle carries, which `startpoint.stage_library` downloads from the URL the
# page signed. The platform node declares only the second.
# `frozen_policies` is a hierarchical run's lower policy (navigation_design.md §4.1
# B6), downloaded from the URL the page signed like a library checkpoint
# (`policies.stage`); the platform node declares the same name.
# `teacher_checkpoints` is a distillation's teachers (training_pipeline_design.md
# §5.6), staged by the same `policies` table as `frozen_policies`: a Library teacher
# from the URL the page signed, a teacher this machine trained in the same Training
# Flow from its own run tree (training_flow_design.md H4).
FILLS: Dict[str, Tuple[str, ...]] = {
    "helper": ("config", "log_dir", "motions", "motions_local", "checkpoint",
               "checkpoint_storage", "robot_usd", "frozen_policies", "teacher_checkpoints"),
    "docker": ("config", "log_dir", "motions", "motions_local", "checkpoint",
               "checkpoint_storage", "robot_usd", "frozen_policies", "teacher_checkpoints"),
}

# Run-scratch directories: staged inputs, never outputs. Everything named here
# is (a) reproducible from its source, (b) excluded from every checkpoint and
# results scanner, and (c) deleted from both ends when the run finishes.
#
# The exclusion is not tidiness. `_ckpt` holds the SEED checkpoint a resume was
# started from; a scanner that finds it treats a run that produced nothing as a
# run that produced a policy, and `_resolve_sim_policy`'s workspace-wide
# newest-first pick would make someone else's seed the sim2sim default.
# `_flow` holds a Training Flow's reused upstream checkpoints
# (`<workspace>/training/runs/_flow/<flow_id>/`), inputs pinned from the library.
TRANSIENT_DIRS: Tuple[str, ...] = ("_motions", "_payload", "_robot",
                                  "_robot_model", "_ckpt", "_frozen", "_teachers", "_flow")

# Where the resume seed is staged ON THE TARGET. Never on the helper's own disk
# for an SSH run: `sftp_put_file` sends the resolved original straight across,
# so a multi-hundred-MB checkpoint is not doubled locally and no `model_*.pt`
# ever appears inside a local run dir.
CKPT_DIR = "_ckpt"


def fills(lane: str) -> Tuple[str, ...]:
    """The placeholder names ``lane`` can fill. Unknown lane -> empty, which
    refuses everything rather than defaulting to the permissive answer."""
    return FILLS.get(lane, ())
