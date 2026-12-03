# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0

"""UnitPort Isaac Lab training launcher.

This script mirrors Isaac Lab's ``rsl_rl/train.py`` but adds one critical step:
it imports a UnitPort-compiled ``@configclass`` config file and registers it as
a gymnasium environment **before** the Hydra task resolver runs.

Flow:
  1. Parse CLI args (identical to train.py)
  2. Start Isaac Sim via AppLauncher
  3. Import built-in isaaclab_tasks (registers all official envs)
  4. Import UnitPort compiled config → gymnasium.register("UnitPort-Custom-v0")
  5. Run training via RSL-RL OnPolicyRunner (same code path as train.py)

Usage (called by IsaacLabBackend, not directly)::

    python il_train_launcher.py \\
        --task UnitPort-Custom-v0 \\
        --unitport_config /path/to/compiled_cfg.py \\
        --num_envs 4096 --max_iterations 1500 --seed 42 --headless
"""

from __future__ import annotations

import argparse
import faulthandler
import json
import os
import signal
import sys

# ── A HUNG TRAINER MUST BE ABLE TO SAY WHERE IT IS STUCK ────────────────────
# Measured 2026-09-15: a run stopped dead after `Learning iteration 199/1000`
# with the process still alive and the GPU pinned at a constant 45%. By the
# time anyone looked the process was gone and the run directory had been
# reaped, so there was no stack to read and no way to tell a stuck simulator
# from a stuck reader on the other end of the pipe. Nothing here could answer
# the only question worth asking, which is WHERE.
#
# Two registrations, and they answer different questions:
#   * `enable()` — a HARD crash (segfault, abort inside a CUDA or physics
#     library) prints a Python stack instead of dying silently. Those come
#     from native code, which no `except` can catch.
#   * `register(SIGUSR1)` — a LIVE process prints its stack on request and
#     keeps running (`chain=False`, and the default action for SIGUSR1 is to
#     terminate, so registering it is also what stops a diagnostic signal from
#     killing a paid run). The agent sends it when the trainer has gone quiet.
#
# Both write to the real stderr, captured to `stdout=STDOUT` by the agent, so
# the stack lands in the run log the user is already reading. SIGUSR1 does not
# exist on Windows; the launcher only ever runs on a Linux node, and the guard
# is here so a developer running it elsewhere gets no import-time surprise.
faulthandler.enable()
if hasattr(signal, "SIGUSR1"):
    faulthandler.register(signal.SIGUSR1, all_threads=True, chain=False)

# ── Bootstrap RELEASE/src onto sys.path ──
# The compiled per-run env_cfg file emitted by env_cfg_compiler.py contains
# imports like ``from application.training.amp import mdp_events`` — these
# resolve fine in the main UnitPort app (where ``src/`` is on sys.path via
# main.py / venv entry) but the Isaac Sim subprocess is launched with a
# vanilla environment whose sys.path doesn't include our project tree. The
# launcher itself lives at:
#     <RELEASE>/src/application/training/isaac_lab/launcher/il_train_launcher.py
# so parents[4] is the project ``src/`` root we need to prepend. Doing this
# unconditionally at the top of the launcher (before any other import that
# might reach into ``application.*``) makes the launcher portable: whatever
# cwd / PYTHONPATH the orchestrator hands us, framework imports always work.
from pathlib import Path as _Path
_SRC_ROOT = _Path(__file__).resolve().parents[4]
if str(_SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(_SRC_ROOT))


def _unitport_rl_overlay() -> str:
    """IT-D7: one RL library on every Isaac Lab generation (rsl-rl-lib 5.x).

    An older installed copy (Isaac Lab 2.3 ships 3.1.2) yields to the payload's
    vendored 5.5.1; the user's environment is not modified. The vendored Isaac
    Lab 3.0 RSL-RL cfg module stays importable as a fallback either way.
    """
    third = _SRC_ROOT / "third_party"
    try:
        from importlib.metadata import version as _dist_version
        installed = _dist_version("rsl-rl-lib")
    except Exception:  # noqa: BLE001
        installed = ""
    try:
        major = int(installed.split(".")[0])
    except ValueError:
        major = 0
    if major >= 5 or not third.is_dir():
        if third.is_dir() and str(third) not in sys.path:
            sys.path.append(str(third))
        return f"installed rsl-rl-lib {installed or '(none)'}"
    sys.path.insert(0, str(third))
    return f"payload rsl-rl-lib 5.5.1 (installed {installed or 'none'} is older)"


_UNITPORT_RL_SOURCE = _unitport_rl_overlay()

# BELOW the bootstrap, and that position is the whole point. This is the first
# `application.*` import in the file, so it is the first one that needs
# _SRC_ROOT on sys.path — and in the app there is nothing to notice, because
# main.py put src/ there long before the launcher was imported. Remotely there
# is no app: the payload is a bare directory tree handed to the official Isaac
# image, and an import placed above these three lines died with
# `ModuleNotFoundError: No module named 'application'` before Isaac Sim even
# started. Still module scope (the payload builder walks MODULE-scope imports
# to compute what ships, and a lazily-imported dependency would simply not
# travel); module scope means "a direct child of the module", not "at the top".
from application.training import _stop_control
from application.training.isaac_lab.viz_stream import VizStepMixin as _VizStepMixin
from application.training.isaac_lab.viz_stream import VizStream, engine_label

# ── Auto-accept Omniverse Kit EULA ──
# Must be set BEFORE any isaacsim / omni.* import, otherwise Isaac Sim
# blocks on an interactive license agreement prompt and the launcher hangs.
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")

# Use OmniClient's direct providers rather than starting a separate Hub process
# inside the training container. A failed Hub boot otherwise retries on every
# asset read and can leave the robot's USD references unresolved. Set this before
# importing Isaac/OmniClient; an explicitly configured Hub mode remains honoured.
os.environ.setdefault("OMNICLIENT_HUB_MODE", "disabled")

# ── Dependency precheck ──
# Isaac Sim's bootstrap is expensive (~30s) and emits hundreds of log lines.
# If the Isaac venv is missing one of the Python packages we need, the
# resulting ImportError lands deep in that wall of text and is easy to miss.
# Check the obvious ones up-front and bail out with a one-line, copy-pasteable
# fix instructions BEFORE AppLauncher spends half a minute booting Kit.
def _unitport_precheck() -> None:
    import importlib.util

    # (import_name, pip_name_for_message, isaaclab_extra_for_message)
    # isaaclab_extra is None when the package isn't installable via
    # ``isaaclab.bat -i`` (e.g. core isaaclab itself).
    required = [
        ("isaaclab",       "isaaclab",      None),
        ("isaaclab_tasks", "isaaclab_tasks", None),
        ("isaaclab_rl",    "isaaclab_rl",   None),
        ("gymnasium",      "gymnasium",     None),
        ("torch",          "torch",         None),
        ("rsl_rl",         "rsl-rl-lib",    "rsl_rl"),
    ]
    missing = [row for row in required if importlib.util.find_spec(row[0]) is None]
    if not missing:
        return

    py = sys.executable
    lines = [
        "",
        "============================================================",
        "[UnitPort][PRECHECK] Isaac venv is missing required packages:",
    ]
    for import_name, pip_name, isaaclab_extra in missing:
        lines.append(f"  - {import_name}")
    lines.append("")
    lines.append("Install them into the Isaac venv before retrying:")
    lines.append("")
    for import_name, pip_name, isaaclab_extra in missing:
        if isaaclab_extra:
            lines.append(f"  isaaclab.bat -i {isaaclab_extra}")
            lines.append(f"    (or: \"{py}\" -m pip install {pip_name})")
        else:
            lines.append(f"  \"{py}\" -m pip install {pip_name}")
    lines.append("")
    lines.append("Aborting before Isaac Sim bootstrap.")
    lines.append("============================================================")
    print("\n".join(lines), flush=True)
    sys.exit(2)


_unitport_precheck()

# ── h5py MUST be imported before SimulationApp / AppLauncher ──
# Isaac Sim ships its own HDF5 runtime as part of Kit. If h5py is imported
# *after* the sim has booted, the two HDF5 libraries race for the same
# global symbol table and training crashes randomly (segfault, "invalid
# file signature", or hangs at the first save_interval). Importing h5py
# first pins our HDF5 in the process before Kit gets a chance to load its
# own copy. Wrapped in a try-block so a missing optional h5py install does
# not break launcher bootstrap on machines that don't need it.
try:
    import h5py  # noqa: F401  — side-effect import only
except Exception:
    pass

from isaaclab.app import AppLauncher

# ── 1. CLI args — superset of train.py args + our --unitport_config ──

parser = argparse.ArgumentParser(
    description="UnitPort Isaac Lab Training Launcher",
    # ``fromfile_prefix_chars='@'`` enables argparse's response-file
    # convention: an argv token ``@path/to/argsfile`` is replaced by the
    # whitespace-stripped lines of that file. The Windows bat wrapper
    # (config.py:_write_win_wrapper) uses this to bypass cmd.exe's 8191
    # char line-length limit — without it, AMP runs (large stage_schedule
    # base64 + per-item AMP task_items + N motion file paths) silently
    # truncate mid-line and argparse fails with "expected one argument"
    # for whichever flag happened to land at the cut.
    fromfile_prefix_chars="@",
)
parser.add_argument("--video", action="store_true", default=False)
parser.add_argument("--video_length", type=int, default=200)
parser.add_argument("--video_interval", type=int, default=2000)
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--task", type=str, default="UnitPort-Custom-v0")
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=None)
parser.add_argument("--unitport_config", type=str, default="",
                    help="Path to UnitPort-compiled @configclass Python file")
parser.add_argument("--log_dir", type=str, default="")
parser.add_argument("--load_run", type=str, default="",
                    help="Run directory (or .pt file) to resume training from")
parser.add_argument("--checkpoint", type=str, default="",
                    help="Checkpoint file name inside --load_run (optional)")
parser.add_argument("--unitport_warm_start_actor", action="store_true",
                    help="Warm-start: load only actor-critic weights from the "
                         "checkpoint at --load_run, keep optimizer / "
                         "discriminator / amp_normalizer freshly initialized, "
                         "and reset the iteration counter to 0. Required when "
                         "seeding an AMP-PPO run from a pure PPO checkpoint.")
# ── Phase_1 of AMP_design.yaml §3.custom_robot_assets ──
# When the user wires a RobotAssetNode, the main venv resolves the SKU
# through application.service.robot_assets and passes the absolute
# .usd path here. The launcher then (a) overrides env_cfg.scene.robot.spawn
# .usd_path and (b) runs the deferred USD validation (path b — pxr only
# imports inside the Isaac venv which is exactly where this launcher runs).
parser.add_argument("--unitport_robot_usd", type=str, default="",
                    help="Absolute .usd path resolved from a RobotAsset registry "
                         "entry. Overrides env_cfg.scene.robot.spawn.usd_path "
                         "after the env_cfg is constructed.")
parser.add_argument("--unitport_robot_sku", type=str, default="",
                    help="Canonical robot SKU as produced by "
                         "registers.robots.build_sku(brand, model). The "
                         "single identity carried across the subprocess "
                         "boundary — drives MJCF / USD lookup, RSI joint "
                         "naming, and diagnostic logging. Empty when the "
                         "caller has not wired a robot.")
# ── Training visualisation (knowledges/training_stream_design.md) ──
# OFF unless asked for. The picture costs ~14 us per sampled step and ~2 KB/s of
# stdout (measured on the DGX Spark, 2026-09-20), which is nothing — but a run
# that nobody is watching should still not be paying for it, and a flag that
# defaults on is a flag nobody chose.
parser.add_argument("--unitport_viz", action="store_true", default=False,
                    help="Stream the training env's state so a browser can "
                         "render it. Emits [UnitPort][VIZ] lines on stdout; "
                         "renders nothing and needs no display.")
parser.add_argument("--unitport_viz_hz", type=float, default=10.0,
                    help="Target live frame rate. Realised as a STEP stride, "
                         "not a wall clock, so the stream cannot outlive the "
                         "training loop.")
parser.add_argument("--unitport_viz_env", type=int, default=0,
                    help="Which environment to watch. One env, not a grid.")
parser.add_argument("--unitport_viz_clip_interval", type=int, default=0,
                    help="Record a replay clip every N learning iterations. "
                         "0 disables checkpoint replay.")
parser.add_argument("--unitport_viz_clip_length", type=int, default=0,
                    help="How many control steps one replay clip holds.")
parser.add_argument("--unitport_robot_family", type=str, default="",
                    help="Primary family slug (documented "
                         "registers.families convention: "
                         "RobotSpec.families[0]). Used by the launcher's "
                         "downstream alignment / motion-format dispatch. "
                         "Empty when the caller has not wired a robot.")
# ── Phase_3 of AMP_design.yaml §4.amp_backend ──
# AMP_PPO branch selector. When set to "AMP_PPO", the launcher builds
# an AmpRslRlVecEnvWrapper + AMPOnPolicyRunner pair (imported lazily)
# instead of the standard RslRlVecEnvWrapper + OnPolicyRunner. PPO
# branch is completely untouched in the default case.
parser.add_argument("--unitport_algorithm", type=str, default="PPO",
                    choices=["PPO", "AMP_PPO", "DISTILL"],
                    help="Which training backend to use. 'PPO' (default) "
                         "keeps the legacy code path. 'AMP_PPO' switches to "
                         "the vendored AMP runner + discriminator. 'DISTILL' trains "
                         "a student from the --unitport_teachers checkpoints "
                         "(training_pipeline_design.md §5.4).")
parser.add_argument("--unitport_teachers", type=str, default="",
                    help="DISTILL only: JSON {teacher key: local checkpoint path}, the "
                         "compile's {{TEACHER_<key>}} placeholders substituted by the "
                         "machine that downloaded and sha256-checked the teachers.")
parser.add_argument("--unitport_frozen_policies", type=str, default="",
                    help="A hierarchical run: JSON {policy key: local checkpoint path} of the frozen "
                         "lower policy the env executes, the compile's {{FROZEN_<key>}} placeholders "
                         "substituted by the machine that staged and sha256-checked it.")
parser.add_argument("--unitport_amp_motion_files", type=str, default="",
                    help="Comma-separated list of motion files (amp_legged_gym "
                         "format) loaded via application.training.motion. "
                         "Only consulted when --unitport_algorithm=AMP_PPO.")
parser.add_argument("--unitport_amp_motion_ranges", type=str, default="",
                    help="Comma-separated frame sub-ranges, positionally "
                         "aligned to --unitport_amp_motion_files. Each token is "
                         "'lo:hi' (inclusive → clip is sliced to that segment) "
                         "or '-' (whole file). Absent = all whole-file. Plain "
                         "data: the segment encoding is decoded app-side, this "
                         "worker never imports registers.")
parser.add_argument("--unitport_reference_clips_from", type=int, default=-1,
                    help="Index in --unitport_amp_motion_files where a Task runtime's reference clips "
                         "(Mimic / BeyondMimic tracking) start when an AMP run's style motions share the "
                         "delivery (training_pipeline_design.md A3). -1 (default): the channel has one reader.")
parser.add_argument("--unitport_amp_reward_coef", type=float, default=2.0,
                    help="AMP reward coefficient forwarded to the vendored "
                         "AMPDiscriminator. Default 2.0 matches upstream.")
parser.add_argument("--unitport_amp_preload", type=int, default=2_000_000,
                    help="Number of expert transitions to preload up front. "
                         "0 = stream sampling per update.")
parser.add_argument("--unitport_amp_transition_dt", type=float, default=0.02,
                    help="Time gap between (s, s') transition samples in "
                         "seconds. Should match the env control_dt.")
parser.add_argument("--unitport_amp_task_reward_lerp", type=float, default=0.5,
                    help="Blend coefficient for r_total = (1-l)*style_r + "
                         "l*task_r. Default 0.5 per AMP-PPO_design.yaml "
                         "§1.reward_mixing. Lerp=0 → pure style imitation, "
                         "lerp=1 → pure task reward (AMP disabled).")
parser.add_argument("--unitport_amp_lerp_schedule", type=str, default="",
                    help='JSON linear anneal schedule for task_reward_lerp. '
                         'Example: \'{"start":0.75,"end":0.3,"over_iters":2000}\'. '
                         'Empty string = constant lerp (no schedule).')
parser.add_argument("--unitport_amp_share_schedule", type=str, default="",
                    help="JSON Task share schedule (training_design.md Part 5: mode constant / ramp / "
                         "adaptive, measure goals / reward, the Task progress items and reward terms). "
                         "Empty = the legacy --unitport_amp_task_reward_lerp / --unitport_amp_lerp_schedule, "
                         "converted by share_curriculum.spec_from_legacy.")
parser.add_argument("--unitport_amp_task_filter", type=str, default="",
                    help="Filter motion clips by task tag before building "
                         "the AMP dataset. Only clips whose inferred or "
                         "manifest-declared task_tag matches this value are "
                         "kept. Comma-separated for multi-tag (e.g. 'walk,trot'). "
                         "Empty = no filtering (all clips used).")
parser.add_argument("--unitport_amp_task_labels", type=str, default="",
                    help="JSON dict {filename_stem: tag} from canvas tag "
                         "table editor. Overrides auto-inferred tags.")
parser.add_argument("--unitport_amp_task_items", type=str, default="",
                    help="Base64-encoded JSON list of TaskItem dicts "
                         "(id, motion_tag, command_ranges, clip_ref, ...) "
                         "from CommandSchema.task_items. Enables "
                         "command-conditioned AMP expert sampling: "
                         "each env's current velocity command is mapped "
                         "to a task_id and the discriminator's expert "
                         "transitions are drawn from the matching "
                         "sub-buffer. Empty = legacy uniform sampling.")
parser.add_argument("--unitport_amp_replay_buffer_size", type=int, default=1_000_000,
                    help="AMP replay buffer capacity. Default 1M.")
parser.add_argument("--unitport_amp_disc_grad_penalty", type=float, default=10.0,
                    help="R1 gradient penalty lambda for the discriminator. "
                         "Default 10.0 per AMP-PPO_design.yaml.")
parser.add_argument("--unitport_amp_disc_lr", type=float, default=1e-4,
                    help="Separate learning rate for the discriminator. "
                         "0 = share the policy learning rate.")
parser.add_argument("--unitport_amp_disc_label_smoothing", type=float, default=0.9,
                    help="Soft expert BCE target (one-sided label "
                         "smoothing, Salimans 2016). 1.0 = no smoothing, "
                         "0.9 = standard GAN default, lower = stronger "
                         "regularization against discriminator saturation.")
parser.add_argument("--unitport_amp_disc_logit_clamp_max", type=float, default=4.0,
                    help="Upper clamp on discriminator logit BEFORE "
                         "softplus → AMP reward. Defends against runaway "
                         "disc that drives style_reward to 1e4+. Default "
                         "4.0 → softplus(4)≈4.02. Lower for tighter "
                         "capping; raise only if disc legitimately needs "
                         "more headroom.")
parser.add_argument("--unitport_amp_reward_clamp_per_step", type=float, default=50.0,
                    help="Per-step reward bound applied in the AMP "
                         "runner. Defends against physics-explosion "
                         "rewards (1e3-1e6/step) that destroy critic "
                         "learning. ±50 leaves ~1.5× headroom on "
                         "legitimate signal.")
parser.add_argument("--unitport_amp_policy_std_clamp_max", type=float, default=1.5,
                    help="Upper clamp on actor exploration std (AMP "
                         "path). Without it, KL-adaptive LR can push "
                         "std → ∞ → NaN crash. At action_scale=0.25, "
                         "std=1.5 → 0.375 rad/step joint sample.")
parser.add_argument("--unitport_amp_obs_fields", type=str, default="",
                    help="Comma-separated AMP obs term names overriding the "
                         "family-keyed default from "
                         "registers.amp_obs_templates. Each name must be "
                         "registered in application.training.amp.obs_terms. "
                         "Empty = use the dispatch table entry for the "
                         "robot's primary family (quadruped: 43-d default).")
parser.add_argument("--unitport_amp_no_auto_inject_ref_obs", action="store_true",
                    help="Disable auto-injection of reference-clip observations "
                         "into the discriminator input. Defaults to enabled.")
parser.add_argument("--unitport_amp_phase_mode", type=str, default="loop",
                    choices=["loop", "once", "clamp"],
                    help="Motion clip playback mode forwarded from "
                         "training_motion.phase_mode. Metadata-only today "
                         "(amp_data_provider does not branch on this yet); "
                         "stamped onto run_meta for provenance.")
parser.add_argument("--unitport_amp_no_random_start_phase", action="store_true",
                    help="Disable randomising the start phase per episode. "
                         "Metadata-only today (build_rsi_pool always samples "
                         "n_frames uniformly across clips).")
parser.add_argument("--unitport_amp_disc_overrides_file", type=str, default="",
                    help="Path to a JSON sidecar containing user-edited "
                         "AMP discriminator function bodies "
                         "(disc_forward / disc_compute_grad_pen / "
                         "disc_predict_reward). The main process emits "
                         "this when the user opens the discriminator "
                         "Source Code editor and saves changes; the "
                         "subprocess re-imports the registry fresh, so "
                         "without the sidecar the edits would be lost. "
                         "Empty / missing file = use registry defaults.")
parser.add_argument("--unitport_amp_rsi_prob", type=float, default=0.0,
                    help="AMP Reference-State Initialization probability per "
                         "reset. 0.0 disables (default). 0.8 recommended for "
                         "warm AMP training. Distinct namespace from the "
                         "legacy --unitport_rsi_prob which drives the "
                         "reference_frame_0 init_pose mode.")
parser.add_argument("--unitport_amp_rsi_n_frames", type=int, default=20000,
                    help="Number of frames sampled from expert motion clips "
                         "into the RSI pool at launcher startup.")
# AMP mode (b) -- imitate the POSTURE while the speed is free to vary. The
# expert transition is drawn from the reference played at a factor in this
# band, which is how a single recording covers a range of speeds (the shape
# community gait work uses). 1.0/1.0 is the recorded speed and is the default:
# the cloud emits this pair only when the canvas asks for it, so a node running
# an older agent still accepts every mode-(a) run.
# ── The deterministic probe (user ruling 2026-09-15) ────────────────────────
# It pauses training for tens of seconds, so how often it runs is the canvas's
# decision and not a constant. The DEFAULTS HERE ARE THE CANVAS'S DEFAULTS:
# enabled, interval 0 (= the last iteration before export and nothing else),
# 500 measurement steps. That equality is what lets the compile omit the whole
# block from the metadata sidecar when nobody changed it, which is what keeps
# every frozen baseline byte-identical.
parser.add_argument("--unitport_probe_enabled", type=int, default=1,
                    help="1 to measure the DETERMINISTIC policy (the one that "
                         "is exported and deployed) at the points below; 0 to "
                         "never measure it. Off means the run is judged only "
                         "on the stochastic rollout it trains from.")
parser.add_argument("--unitport_probe_interval", type=int, default=0,
                    help="Measure every N iterations as well as at the end. "
                         "0 (the default) measures ONLY the last iteration "
                         "before export, which is the policy a person deploys.")
parser.add_argument("--unitport_probe_steps", type=int, default=500,
                    help="Measurement steps per probe. Warmup is a fifth of "
                         "this. Fewer is faster and noisier.")
parser.add_argument("--unitport_action_std_mode", choices=("learned", "capped", "fixed"),
                    default="learned",
                    help="PPO action noise: learned (rsl_rl default), learned under "
                         "--unitport_action_std as a cap, or held fixed at init_noise_std.")
parser.add_argument("--unitport_action_std", type=float, default=0.0,
                    help="The cap of the PPO action noise (capped only).")
parser.add_argument("--unitport_action_std_min", type=float, default=0.0,
                    help="The floor of the PPO action noise (capped only; 0: none).")
parser.add_argument("--unitport_critic_lr", type=float, default=0.0,
                    help="A fixed critic learning rate (0: the critic follows the actor's rate).")
parser.add_argument("--unitport_lr_min", type=float, default=0.0,
                    help="Lower bound of the adaptive learning rate (0: rsl_rl's own).")
parser.add_argument("--unitport_lr_max", type=float, default=0.0,
                    help="Upper bound of the adaptive learning rate (0: rsl_rl's own).")
parser.add_argument("--unitport_actor_init_output_scale", type=float, default=1.0,
                    help="Multiply the actor's output layer by this at construction (1: unchanged), so the first "
                         "actions sit at the action offset; a checkpoint load replaces it.")
parser.add_argument("--unitport_amp_still_threshold", type=float, default=0.0,
                    help="Inert (D22): AMP Still routing reads the Task's Idle buffer from the command "
                         "term. Still parsed so an older compile argv carrying it never reaches hydra.")
parser.add_argument("--unitport_amp_ref_speed_min", type=float, default=1.0,
                    help="Slowest playback factor an expert transition may be "
                         "drawn at, as a multiple of the clip's OWN recorded "
                         "speed. 1.0 = as recorded.")
parser.add_argument("--unitport_amp_ref_speed_max", type=float, default=1.0,
                    help="Fastest playback factor. Equal to the minimum (both "
                         "1.0 by default) means no scaling at all, which takes "
                         "a sampling path identical to the one that existed "
                         "before this flag -- including the random stream.")
# ── Staged training pipeline (STAGE_NODE_DESIGN.yaml §2) ──
parser.add_argument("--unitport_stage_schedule", type=str, default="",
                    help="Base64-encoded JSON StageSchedule. When non-empty, "
                         "the runner iterates through stages, applying each "
                         "stage's parameter overrides on top of the baseline. "
                         "Empty string = single-stage training (backward compat).")
parser.add_argument("--unitport_stage_checkpoint_strategy", type=str,
                    default="both",
                    help="Checkpoint strategy at stage transitions: "
                         "save_on_advance | save_best_per_stage | both.")
# ── RSI (Reference State Initialization) ──
parser.add_argument("--unitport_init_pose_mode", type=str, default="default",
                    help="Init pose mode: default | reference_frame_0 | keyframe | custom. "
                         "When 'reference_frame_0', env resets use AMP clip frames.")
parser.add_argument("--unitport_rsi_prob", type=float, default=1.0,
                    help="Probability [0,1] that a reset uses RSI. 1.0 = always.")
parser.add_argument("--unitport_rsi_sample_mode", type=str, default="frame_0",
                    help="RSI frame selection: frame_0 | uniform_phase.")
parser.add_argument("--unitport_body_mapping", type=str, default="",
                    help="Base64-encoded JSON of the Robot node's body_mapping "
                         "(body_names + IR roles). Legacy RSI fallback for "
                         "robots whose joint table isn't declared per-format "
                         "yet — superseded by --unitport_joint_names_by_ir.")
parser.add_argument("--unitport_active_format", type=str, default="",
                    help="Active asset format the spec compiled against "
                         "(MJCF / USD / URDF). Stage 4: required for "
                         "deterministic clip→robot joint name lookup.")
parser.add_argument("--unitport_joint_names_by_ir", type=str, default="",
                    help="Base64-encoded JSON {ir_role: joint_name} for the "
                         "robot in --unitport_active_format. RSI uses this "
                         "to map clip IR roles → physical joint names "
                         "directly (no body+suffix heuristic).")
parser.add_argument("--unitport_init_pose_keyframe_name", type=str, default="home",
                    help="MJCF keyframe name (when --unitport_init_pose_mode=keyframe). "
                         "Resolved against the robot asset's MJCF (looked up via "
                         "--unitport_robot_sku). Joint angles from the keyframe's "
                         "qpos overwrite env_cfg.scene.robot.init_state.joint_pos.")
parser.add_argument('--unitport_motion_address_maps', type=str, default='',
                    help='Compiler-frozen reviewed motion address maps, base64 JSON.')
parser.add_argument('--unitport_amp_motion_manifests', type=str, default='',
                    help='Compiler-frozen MotionPackage manifests, base64 JSON list aligned with the motion files.')
parser.add_argument('--unitport_amp_motion_columns', type=str, default='',
                    help="Compiler-resolved robot joints a MotionPackage's columns drive, base64 JSON list.")
# Post-training eval (from eval_config canvas node)
parser.add_argument("--unitport_eval_episodes", type=int, default=0,
                    help="Number of eval episodes to run after training. "
                         "0 = skip eval phase entirely.")
parser.add_argument("--unitport_eval_success_threshold", type=float, default=0.8,
                    help="Episode reward / max_reward ratio counted as success "
                         "in eval_results.json.")
parser.add_argument("--unitport_eval_stochastic", action="store_true",
                    help="Use stochastic actions in eval. Default is "
                         "deterministic (mean of the Gaussian policy).")
parser.add_argument("--unitport_save_best_model", action="store_true",
                    help="During training, save the iter with the highest "
                         "reward as model_best.pt alongside the periodic "
                         "save_interval checkpoints.")
parser.add_argument("--unitport_eval_video_dir", type=str, default="",
                    help="If set, eval phase records video into this dir. "
                         "Metadata-only today — gym.wrappers.RecordVideo "
                         "wrapping is not wired in the eval branch yet.")

parser.add_argument(
    "--unitport_headed_experience", type=str, default="",
    help="Isaac Lab install root. When set and the run is headed "
         "(not --headless) and not --video, the launcher generates a minimal "
         "viewport-only experience under <root>/apps/ and selects it — "
         "avoiding the full Kit GUI omni.kit.menu.utils crash.")

parser.add_argument(
    "--unitport_dump_joint_order", action="store_true", default=False,
    help="Probe mode: build the env, print the live PhysX articulation joint "
         "order (= the policy's true action order) alongside the registry's "
         "dumped USD order, write articulation_joint_order.json, then exit "
         "WITHOUT training. Use to confirm/audit the bundle joint-order "
         "alignment per robot before retraining.")

parser.add_argument("--unitport_eval_plan", type=str, default="",
                    help="Base64 encoded frozen UnitPort evaluation plan.")

AppLauncher.add_app_launcher_args(parser)
# IT-D9: Isaac Lab 3.0's AppLauncher no longer declares these two; 2.3's does.
if "--headless" not in parser._option_string_actions:
    parser.add_argument("--headless", action="store_true", default=False)
if "--enable_cameras" not in parser._option_string_actions:
    parser.add_argument("--enable_cameras", action="store_true", default=False)
args_cli, hydra_args = parser.parse_known_args()

from application.training.isaac_lab import il_compat as _il_compat  # noqa: E402

print(f"[UnitPort][train] Isaac Lab generation: {_il_compat.generation()}; RL: {_UNITPORT_RL_SOURCE}", flush=True)


def _split_motion_channel(args):
    """One delivery, two readers (training_pipeline_design.md A3): the AMP style motions keep the head of
    --unitport_amp_motion_files (and of its ranges), a Task runtime's reference clips the tail. Without the flag
    the channel is left whole and the reference reader takes all of it, exactly as before."""
    args.unitport_reference_motion_files = args.unitport_amp_motion_files
    args.unitport_reference_motion_ranges = args.unitport_amp_motion_ranges
    cut = int(getattr(args, "unitport_reference_clips_from", -1))
    if cut < 0:
        return
    files = [p.strip() for p in str(args.unitport_amp_motion_files).split(",") if p.strip()]
    if not 0 < cut < len(files):
        raise ValueError(f"--unitport_reference_clips_from {cut} does not split a channel of {len(files)} file(s)")
    ranges = [r.strip() for r in str(args.unitport_amp_motion_ranges).split(",")] if args.unitport_amp_motion_ranges else []
    if ranges and len(ranges) != len(files):
        raise ValueError(f"--unitport_amp_motion_ranges has {len(ranges)} token(s) for {len(files)} file(s)")
    args.unitport_amp_motion_files = ",".join(files[:cut])
    args.unitport_reference_motion_files = ",".join(files[cut:])
    args.unitport_amp_motion_ranges = ",".join(ranges[:cut]) if ranges else ""
    args.unitport_reference_motion_ranges = ",".join(ranges[cut:]) if ranges else ""


_split_motion_channel(args_cli)

if args_cli.video:
    args_cli.enable_cameras = True

# ── Headed run: select a minimal viewport-only experience ──
# The default headed experience (isaaclab.python.kit) loads the full Kit GUI,
# which crashes during menu construction (omni.kit.menu.utils._build_menu →
# Windows access violation) and maps far more buffers through the scarce GPU
# BAR1 aperture. For a headed (not --headless), non-video run, generate a
# stripped viewport-only experience under the selected install's apps/ and
# point AppLauncher at it. Fail loud — never fall back to the crashing default.
if (not args_cli.headless and not args_cli.video
        and args_cli.unitport_headed_experience and _il_compat.is_il2()):
    from application.training.isaac_lab.launcher.headed_experience import (
        ensure_headed_experience,
    )
    args_cli.experience = ensure_headed_experience(
        _Path(args_cli.unitport_headed_experience)
    )
    print(
        f"[UnitPort][train] Headed run: using minimal experience "
        f"'{args_cli.experience}' (full Kit GUI skipped to avoid the "
        f"menu-build crash).",
        flush=True,
    )

sys.argv = [sys.argv[0]] + hydra_args

# ── 2. Start Isaac Sim ──

if not _il_compat.is_il2():
    # 3.0 decides the window by visualizer: none headless, Kit when headed or recording.
    if args_cli.headless and not args_cli.video:
        args_cli.visualizer = ["none"]
    elif "kit" not in (getattr(args_cli, "visualizer", None) or []):
        args_cli.visualizer = list(getattr(args_cli, "visualizer", None) or []) + ["kit"]
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

# ── 2.5. Force performance renderer when training non-headless ──
#
# Default Isaac Sim startup with --headless=False uses RTX-RaytracedLighting
# with full DLSS / TAA / shadows / reflections / ambient occlusion. With
# 4096 envs that turns the viewport into a ~5 fps slideshow and chokes the
# GPU memory needed for the actual training. The user almost never wants
# pretty rendering during training — they just want a sanity-check window
# of "is the robot still upright?". Knee-cap the renderer to a low-fidelity
# raster-only preset so the viewport stays usable.
#
# Skipped when:
#   - --headless: nothing to render anyway
#   - --video:    user explicitly wants pretty frames for the recording
try:
    if not args_cli.headless and not args_cli.video:
        import carb
        _carb = carb.settings.get_settings()

        # Force RaytracedLighting (cheap raster-with-RT-shadows) instead of
        # PathTracing. RaytracedLighting is the default but some builds /
        # experience files flip to PathTracing — be defensive.
        _carb.set("/rtx/rendermode", "RaytracedLighting")

        # Cheapest AA: FXAA (op=1). DLAA / DLSS / TAA all cost more.
        _carb.set("/rtx/post/aa/op", 1)

        # Kill the expensive RT effects
        _carb.set("/rtx/reflections/enabled", False)
        _carb.set("/rtx/translucency/enabled", False)
        _carb.set("/rtx/ambientOcclusion/enabled", False)
        _carb.set("/rtx/raytracing/sssLighting/enabled", False)
        _carb.set("/rtx/raytracing/fractionalCutoutOpacity", False)

        # Use rasterized shadows instead of ray-traced
        _carb.set("/rtx/raytracing/shadows/enabled", False)
        _carb.set("/rtx/shadows/denoiser/enabled", False)

        # Cap path-tracing in case it sneaks in via a custom experience
        _carb.set("/rtx/pathtracing/totalSpp", 1)
        _carb.set("/rtx/pathtracing/maxBounces", 0)
        _carb.set("/rtx/pathtracing/maxBouncesLights", 0)

        # Viewport render scale. 1.0 = render at native viewport resolution
        # (sharp). The earlier 0.5 (quarter pixel count) was too blurry for a
        # usable sanity window — rendering at half res and upscaling smears the
        # whole image, made worse by the fast-forward motion of training. This
        # only affects viewport cost, never physics/training; lower it (e.g.
        # 0.75) if the viewport stutters. Future UI: expose as a user knob.
        _carb.set("/app/viewport/defaultRenderScale", 1.0)
        _carb.set("/app/viewport/grid/enabled", False)

        # Drop expensive post-processing
        _carb.set("/rtx/post/dlss/execMode", 0)        # 0 = off
        _carb.set("/rtx/post/motionblur/enabled", False)
        _carb.set("/rtx/post/dof/enabled", False)
        _carb.set("/rtx/post/bloom/enabled", False)
        _carb.set("/rtx/post/lensDistortion/enabled", False)
        _carb.set("/rtx/post/lensFlares/enabled", False)
        _carb.set("/rtx/post/chromaticAberration/enabled", False)

        # Skip material loading caches that don't matter for low-fi viewing
        _carb.set("/rtx/sceneDb/ambientLightIntensity", 1.0)

        print(
            "[UnitPort][train] Non-headless mode: forced RaytracedLighting "
            "+ FXAA + half-res viewport + RT effects off so the training "
            "viewport stays at a usable framerate. Pass --video for "
            "high-quality rendering instead.",
            flush=True,
        )
except Exception as _exc:
    # Carb tweaks are best-effort — never block training startup on a
    # rendering preference.
    print(f"[UnitPort][train] Could not apply low-fi render preset "
          f"(non-fatal): {_exc}", flush=True)

# ── 3. Post-launch imports (need sim running) ──

import importlib.util
import logging
import os
import time
from datetime import datetime
from pathlib import Path

import gymnasium as gym
import torch
from rsl_rl.runners import OnPolicyRunner

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.utils.dict import print_dict
from isaaclab.utils.io import dump_yaml

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper

import isaaclab_tasks  # noqa: F401 — registers all built-in tasks

logger = logging.getLogger(__name__)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False

# ── 4. Register UnitPort custom environment ──

_unitport_env_cfg = None
_unitport_ppo_cfg = None

if args_cli.unitport_config and not os.path.isfile(args_cli.unitport_config):
    # FAIL HERE, not sixty seconds of Isaac boot later.
    #
    # This used to be part of the `if` below, so a --unitport_config that named
    # nothing simply skipped registration. main() then fell through to the
    # built-in-task branch and gymnasium raised
    # NameNotFound: Environment UnitPort-Custom doesn't exist — an error
    # that mentions neither the path nor the fact that a file was missing, and
    # arrives after the whole simulator has started. Measured on a platform GPU
    # on 2026-08-26, where the dispatcher had passed the literal string
    # "{{CONFIG}}" (its caller never substituted the cloud's placeholders).
    #
    # A missing config is never recoverable: everything this launcher exists to
    # do is defined by that file. There is nothing to fall back to that would not
    # be a different experiment wearing this run's id.
    print(
        f"[UnitPort] --unitport_config points at a file that does not exist: "
        f"{args_cli.unitport_config!r}. Nothing was compiled to this path, so there "
        f"is no env-cfg to register and no training to run. If that value looks like "
        f"a {{{{PLACEHOLDER}}}}, whoever dispatched this run did not substitute it.",
        flush=True,
    )
    sys.exit(2)

if args_cli.unitport_config and os.path.isfile(args_cli.unitport_config):
    # Path-traversal boundary (Plan finding P2-2). The launcher will
    # ``exec_module`` whatever Python file ``--unitport_config`` points
    # at, so the path must be inside PROJECTS_DIR (where the canvas
    # compiler emits compiled @configclass files). A path outside that
    # tree is either a developer typo or a hostile launcher invocation —
    # fail fast either way.
    #
    # Why we don't ``from unitport_sdk import Paths`` here (CLAUDE.md §1.8):
    # the SDK pulls PyQt6 at module-import time (``unitport_sdk.logger``),
    # which is NOT installed in Isaac Sim's bundled Python. The previous
    # code swallowed the ImportError and silently used
    # ``<RELEASE>/projects`` as PROJECTS_DIR — that path is the SOURCE
    # tree default, NOT the user's actual workspace. When the user
    # configured USER_CONFIG_DIR to an external drive (e.g. A:\UnitPort\
    # <workspace_uuid>\), every emitted config file lived under there,
    # but this boundary check compared against the source-tree default
    # and rejected EVERY file. Resolve PROJECTS_DIR with stdlib only,
    # mirroring ``unitport_sdk.sys.Paths._resolve_dynamic`` exactly so
    # the subprocess sees the same workspace the main app does.
    def _resolve_projects_dir() -> _Path:
        import configparser

        project_root = _SRC_ROOT.parent  # <RELEASE>/

        def _read_resource(ini_path: _Path, key: str) -> str:
            try:
                cp = configparser.ConfigParser(strict=False)
                if ini_path.exists():
                    cp.read(ini_path, encoding="utf-8")
                return cp.get("Resources", key, fallback="").strip()
            except Exception:
                return ""

        # 1) USER_CONFIG_DIR — bootstrap shim first, then system.ini.
        #    user.ini cannot determine its own location (chicken-egg),
        #    so user_config_dir is read from system.ini ONLY.
        shim_path = _Path.home() / ".unitport_paths.ini"
        user_cfg_raw = _read_resource(shim_path, "user_config_dir")
        if not user_cfg_raw:
            system_ini = _SRC_ROOT / "config" / "system.ini"
            user_cfg_raw = _read_resource(system_ini, "user_config_dir")
        if not user_cfg_raw:
            # CLAUDE.md §1.8: no silent fallback to a source-tree default.
            # USER_CONFIG_DIR has no factory default (parent CLAUDE.md §1.4).
            # If we reach here, the install wizard never ran — which means
            # the subprocess was launched from an unconfigured app state,
            # a real bug worth surfacing.
            raise RuntimeError(
                "[UnitPort] USER_CONFIG_DIR not configured — neither "
                f"{shim_path} nor system.ini[Resources].user_config_dir "
                "is set. The install wizard's DataDirectoryPage must run "
                "before any training subprocess is launched."
            )
        user_cfg = _Path(user_cfg_raw).expanduser()
        if not user_cfg.is_absolute():
            user_cfg = project_root / user_cfg
        # USER_INI overlay for projects_dir (user.ini wins over system.ini
        # for Tier-B paths, matching Paths._read_resource).
        user_ini = user_cfg / "user.ini"
        projects_raw = _read_resource(user_ini, "projects_dir") or _read_resource(
            _SRC_ROOT / "config" / "system.ini", "projects_dir"
        )
        if projects_raw:
            p = _Path(projects_raw).expanduser()
            return (p if p.is_absolute() else (project_root / p)).resolve()
        return (user_cfg / "projects").resolve()

    _cfg_resolved = _Path(args_cli.unitport_config).resolve()
    try:
        _projects_root = _resolve_projects_dir()
    except Exception as exc:
        # Loud failure — never substitute a wrong default (CLAUDE.md §1.8).
        print(
            f"[UnitPort] Failed to resolve PROJECTS_DIR in subprocess: {exc}",
            flush=True,
        )
        sys.exit(2)
    if not _cfg_resolved.is_relative_to(_projects_root):
        print(
            f"[UnitPort] Refusing to load unitport_config outside PROJECTS_DIR: "
            f"{_cfg_resolved} (root: {_projects_root})",
            flush=True,
        )
        sys.exit(2)

    print(f"[UnitPort] Loading compiled config: {args_cli.unitport_config}")
    spec = importlib.util.spec_from_file_location("unitport_env_cfg", args_cli.unitport_config)
    _cfg_mod = importlib.util.module_from_spec(spec)
    # Register in sys.modules BEFORE exec — @configclass (dataclass) needs
    # the module in sys.modules to resolve __dict__ during class creation.
    sys.modules["unitport_env_cfg"] = _cfg_mod
    try:
        spec.loader.exec_module(_cfg_mod)
    except Exception:
        # The compiled configuration has definitively failed. Preserve its
        # traceback and exit status even if simulator shutdown callbacks would
        # terminate the interpreter independently during normal unwinding.
        import traceback as _cfg_traceback

        _cfg_traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)

    _il_compat.check_compiled_for(getattr(_cfg_mod, "UNITPORT_ISAAC_LAB_TARGET", None))
    _unitport_env_cfg = getattr(_cfg_mod, "UnitPortEnvCfg", None)
    _unitport_ppo_cfg = getattr(_cfg_mod, "PPORunnerCfg", None)

    if _unitport_env_cfg is not None:
        gym.register(
            id="UnitPort-Custom-v0",
            entry_point=getattr(_cfg_mod, "UNITPORT_ENV_CLASS", "isaaclab.envs:ManagerBasedRLEnv"),
            disable_env_checker=True,
            kwargs={
                "env_cfg_entry_point": _unitport_env_cfg,
            },
        )
        print(f"[UnitPort] Registered gymnasium env: UnitPort-Custom-v0")
    else:
        print(f"[UnitPort] WARNING: UnitPortEnvCfg not found in {args_cli.unitport_config}")

# ── 5. Training ──


def _resolve_entry_point(entry_point):
    """Resolve an entry point that may be a string 'module:Class', a class, or an instance."""
    if entry_point is None:
        raise ValueError("entry_point is None")
    if isinstance(entry_point, str):
        # "module.path:ClassName" format
        if ":" in entry_point:
            mod_path, cls_name = entry_point.rsplit(":", 1)
        elif "." in entry_point:
            mod_path, cls_name = entry_point.rsplit(".", 1)
        else:
            raise ValueError(f"Cannot parse entry point: {entry_point}")
        import importlib
        mod = importlib.import_module(mod_path)
        cls = getattr(mod, cls_name)
        return cls() if callable(cls) else cls
    if callable(entry_point):
        return entry_point()
    return entry_point


def _amp_motion_manifests(args_cli, count):
    """``--unitport_amp_motion_manifests``: one frozen MotionPackage manifest (or None) per motion file, or None."""
    import base64
    raw = str(getattr(args_cli, "unitport_amp_motion_manifests", "") or "")
    if not raw:
        return None
    rows = json.loads(base64.b64decode(raw).decode("utf-8"))
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError("--unitport_amp_motion_manifests must hold one entry per motion file")
    return rows


def _parse_motion_ranges(ranges_arg, n_files):
    """Parse ``--unitport_amp_motion_ranges`` into a per-file range list.

    Thin delegate to :func:`application.training.motion.segment_ref.
    parse_motion_ranges_arg` — the pure, torch/registry-free implementation
    (shared with the app-side tests; importable in the Kit venv). Returns a
    list of length ``n_files`` of ``(lo, hi)`` inclusive ranges or ``None``.
    """
    from application.training.motion.segment_ref import parse_motion_ranges_arg
    return parse_motion_ranges_arg(ranges_arg, n_files)


def _preflight_robot_usd(env_cfg):
    """Resolve the robot's complete USD before the spawner can mask an empty asset.

    Keep the returned stage alive through environment creation so its loaded
    layers remain available to USD's layer registry when the spawner references
    them. This validates the selected asset without changing its path or physics.
    """
    from pxr import Pcp, Sdf, Usd, UsdPhysics
    from pathlib import Path, PurePosixPath
    import posixpath

    # Only a LAYER can carry prims; a material Kit resolves itself (OmniPBR.mdl)
    # or a texture is appearance. Same line as backend usd_reader.is_layer_path.
    LAYER_SUFFIXES = (".usd", ".usda", ".usdc", ".usdz", ".sdf")
    import stat
    import tempfile
    import zipfile

    spawn = env_cfg.scene.robot.spawn
    usd_path = str(spawn.usd_path)
    local = Path(usd_path)
    if "://" in usd_path or usd_path.startswith("nucleus:") or not local.is_absolute():
        raise RuntimeError("Robot USD must be a local verified asset from your storage; "
                           f"remote asset paths are forbidden: {usd_path!r}")
    try:
        if not local.is_file():
            raise RuntimeError("the staged robot asset is missing")
        # Read individual local layers before composing anything. Composition
        # would resolve references and could fetch a remote asset first.
        packaged = local.suffix.lower() == ".usdz"
        members = []
        if packaged:
            with zipfile.ZipFile(local) as archive:
                members = archive.namelist()
                infos = archive.infolist()
                if any("\\" in info.orig_filename or info.orig_filename != info.filename
                       for info in infos):
                    raise RuntimeError("USDZ contains an unsafe asset path")
                if len(set(members)) != len(members) or len({n.casefold() for n in members}) != len(members):
                    raise RuntimeError("USDZ contains duplicate asset paths")
                if sum(info.file_size for info in infos) > 2_000_000_000:
                    raise RuntimeError("USDZ expanded assets exceed the robot size limit")
                if any(stat.S_ISLNK(info.external_attr >> 16) for info in infos):
                    raise RuntimeError("USDZ symbolic links are forbidden")
            if any(PurePosixPath(n).is_absolute() or ".." in PurePosixPath(n).parts
                   or "\\" in n or ":" in n or posixpath.normpath(n) != n.rstrip("/")
                   for n in members):
                raise RuntimeError("USDZ contains an unsafe asset path")
            layers = [n for n in members if PurePosixPath(n).suffix.lower() in (".usd", ".usda", ".usdc")]
            if not layers:
                raise RuntimeError("USDZ contains no USD layer")
            if members[0] != layers[0]:
                raise RuntimeError("USDZ must store its root USD layer first")
        else:
            layers = [""]
        for name in layers:
            layer = Sdf.Layer.FindOrOpen(f"{local}[{name}]" if packaged else str(local))
            if layer is None:
                raise RuntimeError(f"could not parse local layer {name!r}")
            dependencies = set(layer.GetExternalReferences()) | set(layer.GetExternalAssetDependencies())
            # Sdf's composition-dependency list omits asset-valued attributes
            # such as textures. Inspect authored fields without composing them.
            def collect_assets(value):
                if isinstance(value, Sdf.AssetPath):
                    dependencies.add(value.path)
                elif isinstance(value, (Sdf.Reference, Sdf.Payload)):
                    dependencies.add(value.assetPath)
                elif hasattr(value, "GetAppliedItems"):
                    for item in value.GetAppliedItems():
                        collect_assets(item)
                elif isinstance(value, dict):
                    for item in value.values():
                        collect_assets(item)
                elif isinstance(value, (list, tuple)) or type(value).__name__ == "AssetPathArray":
                    for item in value:
                        collect_assets(item)

            def inspect_spec(path):
                spec = layer.GetObjectAtPath(path)
                if spec is not None:
                    for key in spec.ListInfoKeys():
                        # Numeric layer offsets have no Python field conversion
                        # in USD 25 and cannot contain asset references.
                        if key == "subLayerOffsets":
                            continue
                        collect_assets(spec.GetInfo(key))

            layer.Traverse(Sdf.Path.absoluteRootPath, inspect_spec)
            for ref in dependencies:
                if not ref:
                    continue
                if (":" in ref or "\\" in ref or PurePosixPath(ref).is_absolute()
                        or "[" in ref or "]" in ref):
                    raise RuntimeError(f"external USD asset dependency is forbidden: {ref!r}")
                target = posixpath.normpath(posixpath.join(posixpath.dirname(name), ref))
                if target == ".." or target.startswith("../"):
                    raise RuntimeError(f"USD asset dependency {ref!r} leaves the verified asset")
                if packaged and target in members:
                    continue
                if PurePosixPath(ref).suffix.lower() in LAYER_SUFFIXES:
                    raise RuntimeError(f"USD composition dependency {ref!r} is not contained in the verified asset")
        if packaged:
            # Newton's texture loader needs filesystem paths. Only extract once
            # every authored dependency was proven to stay inside this package.
            unpacked = Path(tempfile.mkdtemp(prefix="usd-", dir=str(local.parent)))
            with zipfile.ZipFile(local) as archive:
                archive.extractall(unpacked)
            local = unpacked / layers[0]
            spawn.usd_path = str(local)
        stage = Usd.Stage.Open(str(local), load=Usd.Stage.LoadAll)
    except Exception as exc:
        raise RuntimeError(
            f"Robot USD preflight could not open {usd_path!r}: {exc}. "
            "Training has not started."
        ) from exc
    if stage is None:
        raise RuntimeError(f"Robot USD preflight could not open {usd_path!r}. Training has not started.")
    root = stage.GetDefaultPrim()
    if not root:
        raise RuntimeError(
            f"Robot USD preflight failed for {usd_path!r}: no valid defaultPrim; "
            "the robot spawner cannot reference this asset."
        )
    # Validate the same variant selection the spawner will apply. Session-layer
    # opinions must never be written back to the user's file or download cache.
    variants = getattr(spawn, "variants", None) or {}
    stage.SetEditTarget(stage.GetSessionLayer())
    for name, selection in variants.items():
        variant = root.GetVariantSet(name)
        if selection not in variant.GetVariantNames():
            raise RuntimeError(
                f"Robot USD preflight failed for {usd_path!r}: "
                f"variant {name!r} has no selection {selection!r}."
            )
        variant.SetVariantSelection(selection)
    # An arc to a prim absent from a layer that DID resolve hides nothing: that
    # layer was read in full (DeepRobotics Lite3's foot visuals).
    errors = [e for e in _il_compat.usd_composition_errors(stage)
              if not isinstance(e, Pcp.ErrorUnresolvedPrimPath)]
    if errors:
        details = "\n".join(str(error) for error in errors)
        raise RuntimeError(
            f"Robot USD preflight failed for {usd_path!r}: unresolved USD composition. "
            f"Check the asset's referenced files and the USD resolver.\n{details}"
        )
    if not any(prim.HasAPI(UsdPhysics.RigidBodyAPI) for prim in Usd.PrimRange(root)):
        raise RuntimeError(
            f"Robot USD preflight failed for {usd_path!r}: no rigid bodies under "
            f"defaultPrim {root.GetPath()}. The asset is empty or lacks rigid-body "
            "physics; check its referenced files and USD resolver."
        )
    if _il_compat.is_il2():
        # 2.3's PhysX builds no joints from nested rigid bodies; train a PhysX-layout copy in the run dir.
        layout = _il_compat.physx_body_layout(stage, local.with_name(local.stem + ".physx.usda"))
        if layout is not None:
            spawn.usd_path = layout["path"]
            print(f"[UnitPort][train] PhysX body layout: {layout['moved']} of {layout['bodies']} rigid bodies "
                  "moved to the robot root (Isaac Lab 2.3 PhysX); world frames unchanged", flush=True)
            stage = Usd.Stage.Open(layout["path"], load=Usd.Stage.LoadAll)
    return stage


_TASK_ITEMS_CACHE = {}


def _still_pose_clip(env, item, term_names, foot_frames, transition_dt, speed_max, like):
    """The Robot node's Idle pose as a static AMP clip, read off the live robot.

    The env's default joint positions ARE the Idle pose (env_cfg_compiler ``_idle_pose``). The pose is written into
    env 0 the way ``reference_clips.replay_bodies`` writes a Mimic frame, and every field is then read through the
    SAME env-side AMP readers the policy side uses, so the expert row and a policy standing in that pose agree to the
    bit. Standing is static: every velocity is zero. Enough frames are kept for the fastest playback factor.
    """
    import math
    import numpy as np
    import torch
    from application.training.amp.obs_terms import _joint_pos_env, _toe_pos_local_env
    from application.training.isaac_lab.reference_clips import replay_bodies, t as _t
    from application.training.motion.clip import MotionClip
    from application.training.motion.validator import validate_clip

    act = dict(getattr(item, "activation", None) or {})
    base = env.unwrapped
    robot = base.scene["robot"]
    default_root = _il_compat.default_root_state(robot)[0:1]  # canonical (x,y,z,w)
    height = float(act.get("height") or default_root[0, 2])
    q = _t(robot.data.default_joint_pos)[0:1].clone()
    root_pos = torch.tensor([[0.0, 0.0, height]], device=q.device, dtype=q.dtype)
    root_quat = default_root[:, 3:7].clone().to(q.dtype)
    replay_bodies(base, robot, root_pos, root_quat, q, label="AMP Idle pose")

    class _Probe:
        pass

    probe = _Probe()
    probe.env = env
    probe.unitport_amp_foot_frames = foot_frames
    joint = _joint_pos_env(probe)[0:1].detach().cpu().numpy().astype(np.float64)
    toe = (_toe_pos_local_env(probe)[0:1].detach().cpu().numpy().astype(np.float64)
           if "toe_pos_local" in term_names else None)
    n = max(4, int(math.ceil(float(speed_max))) + 3)
    rep = lambda a: None if a is None else np.repeat(a, n, axis=0)
    roles = list(like.ir_roles) if like is not None else []
    dof = joint.shape[1]
    width = {"joint_pos": dof, "joint_vel": dof, "base_lin_vel_local": 3, "base_ang_vel_local": 3,
             "root_height": 1, "toe_pos_local": 0 if toe is None else toe.shape[1]}
    clip = MotionClip(
        name=f"Idle pose ({act.get('group') or 'all'})",
        format_id=like.format_id if like is not None else "unitport_idle_pose",
        fps=1.0 / float(transition_dt),
        loop_mode="wrap",
        root_pos=np.repeat(root_pos.detach().cpu().numpy().astype(np.float64), n, axis=0),
        root_quat=np.repeat(root_quat.detach().cpu().numpy().astype(np.float64), n, axis=0),
        joint_pos=rep(joint),
        joint_vel=np.zeros((n, dof)),
        toe_pos_local=rep(toe),
        lin_vel=np.zeros((n, 3)),
        ang_vel=np.zeros((n, 3)),
        amp_obs_dim=sum(width.get(x, 0) for x in term_names),
        metadata={"ir_roles": roles, "unitport_source_index": int(act["source_index"]),
                  "unitport_mirrored": False, "unitport_idle_pose": True},
    )
    validate_clip(clip)
    return clip


def _decode_task_items(args_cli):
    """``--unitport_amp_task_items`` -> ``[TaskItem]``, decoded once.

    Base64-wrapped JSON: the CLI carrier avoids shell-escape issues with the
    raw braces and quotes inside the dicts. Two consumers read it — the
    command-conditioned sampler and the per-movement RSI pools — and they must
    see the same list in the same order, because the sampler's item INDEX is
    what the reset event turns back into a movement.
    """
    raw = str(getattr(args_cli, "unitport_amp_task_items", "") or "").strip()
    if not raw:
        return None
    if raw in _TASK_ITEMS_CACHE:
        return _TASK_ITEMS_CACHE[raw]
    import base64 as _b64
    try:
        decoded = _b64.b64decode(raw).decode("utf-8")
        payload = json.loads(decoded)
        out = None
        if isinstance(payload, list) and payload:
            from application.training.command_schema import CommandSchema
            out = list(CommandSchema.from_dict({"task_items": payload}).task_items) or None
            if out:
                print(
                    f"[UnitPort][AMP] Decoded {len(out)} task_item(s) for "
                    f"command-conditioned sampling: {[t.id for t in out]}",
                    flush=True,
                )
    except Exception as exc:  # noqa: BLE001
        raise ValueError(
            "invalid --unitport_amp_task_items; refusing unconditioned imitation"
        ) from exc
    _TASK_ITEMS_CACHE[raw] = out
    return out



def _unitport_scale_actor_output(runner, scale: float) -> None:
    """Scale the actor's output layer (weight and bias) by ``scale`` at construction, so the untrained policy's
    mean action is near zero: its first targets sit at the action offset instead of a random pose. The
    motion-imitation references start this way (MimicKit actor_init_output_scale 0.01). The output layer is the
    last Linear whose width is the action count; none found is an error, never a silent skip."""
    import math as _m
    import torch
    if scale == 1.0:
        return
    if not (0.0 < scale <= 1.0 and _m.isfinite(scale)):
        raise ValueError(f"[il_train_launcher] the actor output scale must be in (0, 1], got {scale}")
    width = int(getattr(runner.env, "num_actions", 0) or 0)
    hits = []
    for name in ("actor", "policy", "actor_critic"):
        root = getattr(runner.alg, name, None)
        if not isinstance(root, torch.nn.Module):
            continue
        actor = getattr(root, "actor", root) if name != "actor" else root
        layers = [m for m in actor.modules() if isinstance(m, torch.nn.Linear) and (not width or m.out_features == width)]
        if layers:
            hits.append(layers[-1])
            break
    if not hits:
        raise RuntimeError("[il_train_launcher] no actor output layer to scale")
    with torch.no_grad():
        hits[0].weight.mul_(scale)
        if hits[0].bias is not None:
            hits[0].bias.mul_(scale)
    print(f"[UnitPort] actor output layer scaled by {scale:g} ({hits[0].in_features}->{hits[0].out_features})", flush=True)


def _unitport_apply_action_std(runner, mode: str, value: float, floor: float = 0.0) -> None:
    """Hold the PPO action noise fixed at ``value`` (the initial noise), or cap it there; ``learned`` leaves rsl_rl's default.

    The std lives on the actor's Gaussian distribution as ``log_std_param`` (or
    ``std_param``). Fixed: set it and stop its gradient, so Adam skips it.
    Capped: the guarded distribution update clamps it into ``[floor, value]`` on every forward (``floor`` 0: none).
    """
    import math as _m
    import torch
    if mode == "learned":
        return
    if not (value > 0.0 and _m.isfinite(value)):
        raise ValueError(f"[il_train_launcher] the {mode} action noise must be a positive std, got {value}")
    if floor and (mode != "capped" or not (0.0 < floor < value and _m.isfinite(floor))):
        raise ValueError(f"[il_train_launcher] an action noise floor needs Bounded exploration and 0 < floor < cap, "
                         f"got floor {floor} for {mode} {value}")
    roots = [getattr(runner.alg, name, None) for name in ("actor", "policy", "actor_critic")]
    seen, hits = set(), []
    for root in roots:
        if not isinstance(root, torch.nn.Module):
            continue
        for module in root.modules():
            if id(module) in seen:
                continue
            seen.add(id(module))
            for name in ("log_std_param", "std_param", "log_std", "std"):
                param = getattr(module, name, None)
                if isinstance(param, torch.nn.Parameter):
                    hits.append((module, name, param))
                    break
    if not hits:
        raise RuntimeError("[il_train_launcher] this rsl_rl build has no action-noise parameter "
                           f"UnitPort can {mode}; choose Learned exploration.")
    if mode == "capped" and not all(getattr(type(m), "_unitport_nan_guarded", False) for m, _, _ in hits):
        raise RuntimeError("[il_train_launcher] a capped action noise needs rsl_rl's modular "
                           "GaussianDistribution; choose Learned or Fixed exploration.")
    for module, name, param in hits:
        is_log = name.startswith("log")
        target = _m.log(value) if is_log else value
        low = (_m.log(floor) if is_log else floor) if floor else None
        with torch.no_grad():
            if mode == "fixed":
                param.fill_(target)
            else:
                param.clamp_(min=low, max=target)
        if mode == "fixed":
            param.requires_grad_(False)
        else:
            setattr(module, "_unitport_log_std_cap" if is_log else "_unitport_std_cap", target)
            if low is not None:
                setattr(module, "_unitport_log_std_floor" if is_log else "_unitport_std_floor", low)
    print(f"[UnitPort] Exploration: {mode} action noise std {value:g}" + (f", floor {floor:g}" if floor else "")
          + f" on {sum(int(p.numel()) for _, _, p in hits)} actions", flush=True)

def _unitport_lr_groups(args) -> dict:
    """The algorithm kwargs of the learning-rate group flags that are set (0 = unset); {} keeps rsl_rl's PPO."""
    out = {}
    for flag, key in (("unitport_critic_lr", "critic_learning_rate"), ("unitport_lr_min", "lr_min"),
                      ("unitport_lr_max", "lr_max")):
        v = float(getattr(args, flag, 0.0) or 0.0)
        if v:
            out[key] = v
    return out


def _unitport_distill_agent(agent_dict, observation_manager, teachers_arg, distill_cfg, log_dir):
    """The DISTILL runner cfg (training_pipeline_design.md §5.4): the compiled plan checked against the downloaded
    teachers, their bytes measured, the task_mode columns measured on the built env, the run record written."""
    from application.training import distill_plan as _DP
    plan = _DP.launch_plan(distill_cfg, _DP.teacher_paths(teachers_arg))
    digests = _DP.verify_checkpoints(plan)
    columns = {}
    if plan["route"] is not None:
        from application.training import advantage_norm as _AN
        columns = _AN.launch_group(observation_manager, plan["route"])
    out = _DP.agent_dict(agent_dict, plan, columns)
    os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
    with open(os.path.join(log_dir, "params", _DP.RUN_RECORD), "w", encoding="utf-8") as _fh:
        json.dump(_DP.run_record(plan, digests), _fh, indent=2)
    print(f"[UnitPort][DISTILL] {len(plan['teachers'])} teacher(s): "
          + ", ".join(f"{t['key']}={t['task_modes']}" for t in plan["teachers"]), flush=True)
    return out


def main():
    """Train with RSL-RL — same logic as Isaac Lab's train.py."""

    # Resolve env config
    task_name = args_cli.task
    if task_name == "UnitPort-Custom-v0" and _unitport_env_cfg is not None:
        env_cfg = _unitport_env_cfg()
    else:
        # Fall back to registry lookup for built-in tasks
        env_cfg = _resolve_entry_point(gym.spec(task_name).kwargs.get("env_cfg_entry_point"))

    # ── Phase_1: RobotAsset usd override + deferred USD validation ──
    if not args_cli.unitport_robot_usd:
        raise RuntimeError("Training requires the user's verified Storage USD; prepare the robot before Run.")
    if args_cli.unitport_robot_usd:
        usd_path = args_cli.unitport_robot_usd
        sku = args_cli.unitport_robot_sku or "<unknown>"
        if "://" in usd_path or usd_path.startswith("nucleus:") or not os.path.isabs(usd_path):
            raise RuntimeError("Remote robot assets are forbidden; use the staged Storage USD.")

        print(f"[UnitPort] RobotAsset override: sku={sku} usd={usd_path}",
              flush=True)
        try:
            # Reach into env_cfg.scene.robot.spawn — the standard ArticulationCfg
            # / UsdFileCfg layout. Wrapped in try because some custom env_cfg
            # variants may bury the robot under a different attribute name.
            env_cfg.scene.robot.spawn.usd_path = usd_path
        except AttributeError as exc:
            raise RuntimeError("Cannot install the user's Storage USD on this environment") from exc

        # The final preflight validates local layers before any USD composition.

    # Override with CLI args
    if args_cli.num_envs is not None:
        env_cfg.scene.num_envs = args_cli.num_envs
    if args_cli.seed is not None:
        env_cfg.seed = args_cli.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # Resolve agent config — build a proper RslRlOnPolicyRunnerCfg
    # Our compiled PPORunnerCfg is flat; RSL-RL needs nested algorithm/policy structure.
    # IT-D7: the RSL-RL 5.x cfg shape on every generation. Isaac Lab 2.3's isaaclab_rl
    # predates RslRlMLPModelCfg, so the vendored Isaac Lab 3.0 cfg module answers there.
    import isaaclab_rl.rsl_rl.rl_cfg as _rl_cfg
    if not hasattr(_rl_cfg, "RslRlMLPModelCfg"):
        import unitport_isaaclab_rl_cfg as _rl_cfg
    RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg = _rl_cfg.RslRlOnPolicyRunnerCfg, _rl_cfg.RslRlPpoAlgorithmCfg
    RslRlMLPModelCfg = _rl_cfg.RslRlMLPModelCfg
    _has_mlp_model_cfg = True

    if _unitport_ppo_cfg is not None:
        _flat = _unitport_ppo_cfg()
        _p = lambda k, d: getattr(_flat, k, d)
    else:
        _p = lambda k, d: d
    # A module compiled for distillation trains only as DISTILL, and DISTILL only from such a module.
    if (str(_p("algorithm_class", "PPO")) == "DISTILL") != (args_cli.unitport_algorithm == "DISTILL"):
        raise ValueError(f"[il_train_launcher] the compiled runner is {_p('algorithm_class', 'PPO')!r} but the "
                         f"launch asks for --unitport_algorithm {args_cli.unitport_algorithm}")
    if args_cli.unitport_teachers and args_cli.unitport_algorithm != "DISTILL":
        raise ValueError("[il_train_launcher] --unitport_teachers is read only by a DISTILL run")

    # ``init_noise_std`` is the DIRECT initial action std (legged_gym
    # convention: 1.0 == std 1.0), consistent across every UnitPort training
    # backend — the AMP vendored ActorCritic already uses it as a raw std
    # (``std_init = init_noise_std * ones``), and the Isaac Lab config compiler
    # now emits it verbatim too. We honour the user's typed value and never
    # exp() it. (The pre-2026-06 build exp()'d it in the compiler, silently
    # inflating a user's 1.0 into std e≈2.718 — that was a bug.) A non-positive
    # value is invalid input → fail loud (§8); legacy log-space canvases must be
    # migrated (bootstrap/migrate_canvas_init_noise_std_direct.py) first.
    import math as _math

    def _init_std(default: float) -> float:
        v = float(_p("init_noise_std", default))
        if v <= 0.0:
            raise ValueError(
                f"[il_train_launcher] init_noise_std must be a positive direct "
                f"std (legged_gym: 1.0 = std 1.0), got {v}. Non-positive values "
                f"were the old log-space convention — re-author the "
                f"il_policy_network node or run "
                f"bootstrap/migrate_canvas_init_noise_std_direct.py."
            )
        return v

    # ── std parameterization (rsl_rl) ──
    # rsl_rl's GaussianDistribution has two modes:
    #   * ``scalar`` (rsl_rl default) — std is a *direct* trainable parameter
    #     with no positivity constraint. PPO updates can drive it negative,
    #     after which ``Normal(mean, negative_std).sample()`` raises
    #     ``RuntimeError: normal expects all elements of std >= 0.0`` and
    #     training crashes mid-run. Hit on PPO-from-scratch + adaptive LR.
    #   * ``log`` — std is parameterized as ``exp(log_std_param)``, so the
    #     sampled std is always strictly positive regardless of update
    #     magnitude. Same expressive capacity, gradient-stable.
    # We force ``log`` for every UnitPort PPO/AMP run; there is no scenario
    # where ``scalar`` is preferable. Override via canvas if ever needed.
    _STD_TYPE = "log"

    # ── NaN guard on rsl_rl GaussianDistribution ──
    # std_type="log" keeps the sampled std positive *only while log_std_param is
    # finite*: exp(NaN)=NaN and Normal(mean, NaN).sample() raises
    # "normal expects all elements of std >= 0.0", so a single Inf in a
    # reward/value loss can NaN-poison the policy hours into a run. Stock rsl_rl
    # has no such guard; the AMP path's vendored ActorCritic does
    # (amp/algorithms/actor_critic.py). We port a MINIMAL version here.
    #
    # CRITICAL (2026-06 fix): this guard must NOT constrain a *healthy* policy's
    # exploration std. The previous version clamped log_std_param IN PLACE to
    # max log(1.5) on EVERY forward — pinning std at exactly 1.5 for any policy
    # that wanted more, so the std stopped being a learnable parameter, never
    # annealed, and the deterministic mean diverged (→ deploy explosion). A NaN
    # guard's only job is to neutralise NaN/Inf; it must never bound learning.
    # So: (1) rewrite the parameter .data ONLY when it is actually non-finite
    # (rescue NaN poisoning, leave a finite parameter completely untouched);
    # (2) apply a generous sentinel clamp [1e-6, 1e3] to the LOCAL *sampling*
    # std only, to satisfy Normal()'s positivity/finiteness precondition without
    # touching the trainable parameter. 1e3 is far above any real exploration
    # std — it catches Inf, not learning. Idempotent across launcher calls.
    if _has_mlp_model_cfg:
        from rsl_rl.modules.distribution import GaussianDistribution as _GD
        if not getattr(_GD, "_unitport_nan_guarded", False):
            from torch.distributions import Normal as _Normal
            # Sentinels for the sampling std — NOT a learning bound.
            _STD_SAMPLE_MIN, _STD_SAMPLE_MAX = 1e-6, 1e3
            _LOG_STD_SENTINEL_MIN = _math.log(_STD_SAMPLE_MIN)
            _LOG_STD_SENTINEL_MAX = _math.log(_STD_SAMPLE_MAX)
            _LOG_STD_FALLBACK = _math.log(0.3)

            def _guarded_update(self, mlp_output):
                mean = mlp_output
                if not torch.isfinite(mean).all():
                    mean = torch.nan_to_num(mean, nan=0.0, posinf=0.0, neginf=0.0)
                if self.std_type == "log":
                    # Rescue the trainable parameter ONLY if poisoned; a finite
                    # log_std_param is left fully learnable / annealable unless
                    # the canvas asked for a cap (_unitport_apply_action_std).
                    _cap = getattr(self, "_unitport_log_std_cap", None)
                    _floor = getattr(self, "_unitport_log_std_floor", None)
                    if _cap is not None or _floor is not None:
                        with torch.no_grad():
                            self.log_std_param.data.clamp_(min=_floor, max=_cap)
                    if not torch.isfinite(self.log_std_param).all():
                        with torch.no_grad():
                            self.log_std_param.data = torch.nan_to_num(
                                self.log_std_param.data,
                                nan=_LOG_STD_FALLBACK,
                                posinf=_LOG_STD_SENTINEL_MAX,
                                neginf=_LOG_STD_SENTINEL_MIN,
                            )
                    std = torch.exp(self.log_std_param).clamp(
                        min=_STD_SAMPLE_MIN, max=_STD_SAMPLE_MAX
                    ).expand_as(mean)
                else:
                    _cap = getattr(self, "_unitport_std_cap", None)
                    _floor = getattr(self, "_unitport_std_floor", None)
                    if _cap is not None or _floor is not None:
                        with torch.no_grad():
                            self.std_param.data.clamp_(min=_floor, max=_cap)
                    if not torch.isfinite(self.std_param).all():
                        with torch.no_grad():
                            self.std_param.data = torch.nan_to_num(
                                self.std_param.data,
                                nan=0.3,
                                posinf=_STD_SAMPLE_MAX,
                                neginf=_STD_SAMPLE_MIN,
                            )
                    std = self.std_param.clamp(
                        min=_STD_SAMPLE_MIN, max=_STD_SAMPLE_MAX
                    ).expand_as(mean)
                self._distribution = _Normal(mean, std)

            _GD.update = _guarded_update
            _GD._unitport_nan_guarded = True

    _algo_cfg = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        learning_rate=float(_p("learning_rate", 0.001)),
        gamma=float(_p("discount_factor", 0.99)),
        lam=float(_p("gae_lambda", 0.95)),
        clip_param=float(_p("clip_param", 0.2)),
        entropy_coef=float(_p("entropy_coef", 0.01)),
        value_loss_coef=float(_p("value_loss_coef", 1.0)),
        use_clipped_value_loss=True,
        max_grad_norm=float(_p("max_grad_norm", 1.0)),
        desired_kl=float(_p("desired_kl", 0.01)),
        schedule=str(_p("schedule", "adaptive")),
        num_learning_epochs=int(_p("num_learning_epochs", 5)),
        num_mini_batches=int(_p("num_minibatches", 4)),
    )

    # 缺口① — recurrent PPO policy (GRU/LSTM). The exact rsl_rl recurrent
    # actor-critic cfg class is version-specific (R1) and can only be resolved
    # against the installed isaaclab_rl wheel. We probe the known name and FAIL
    # LOUD if absent — never silently emit a feed-forward MLP under a recurrent
    # canvas (that would ship a wrong policy, §8). The AMP training path ships a
    # vendored ActorCriticRecurrent and does not depend on this.
    _ppo_rnn_type = str(_p("rnn_type", "none")).strip().lower()
    if _ppo_rnn_type in ("gru", "lstm") and _has_mlp_model_cfg:
        # 缺口① — recurrent PPO on the NEW modular rsl_rl (IsaacLab >= 2.4):
        # the runner builds the policy from per-network model cfgs (actor /
        # critic), exactly like the MLP path below, but with RslRlRNNModelCfg
        # (class_name="RNNModel" → rsl_rl.models.RNNModel = MLP head fed by a
        # GRU/LSTM). The old combined ``policy=RslRlPpoActorCriticRecurrentCfg``
        # only fits the legacy (<=2.3) runner and is handled in the else branch.
        # The onnx exporter detects + rebuilds the recurrent actor from the
        # checkpoint's ``rnn.rnn.*`` + ``mlp.*`` keys (onnx_export
        # _extract_actor_mlp_state_dict, rsl_rl_rnnmodel flavour), emitting the
        # h_in/h_out ports the deploy contract requires — producer (this cfg)
        # and consumer (export + deploy_contract.recurrent) now agree (§8/§11).
        RslRlRNNModelCfg = _rl_cfg.RslRlRNNModelCfg
        _rnn_hidden = int(_p("rnn_hidden_size", 256))
        _rnn_layers = int(_p("rnn_num_layers", 1))
        agent_cfg = RslRlOnPolicyRunnerCfg(
            seed=int(_p("seed", 42)),
            num_steps_per_env=int(_p("num_steps_per_env", 24)),
            max_iterations=int(_p("max_iterations", 1500)),
            save_interval=int(_p("save_interval", 100)),
            experiment_name="unitport_custom",
            run_name="",
            algorithm=_algo_cfg,
            actor=RslRlRNNModelCfg(
                class_name="RNNModel",
                hidden_dims=eval(str(_p("actor_hidden_dims", "[128, 64, 32]"))),
                activation=str(_p("activation", "elu")),
                obs_normalization=bool(_p("unitport_obs_normalization", False)),
                distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
                    init_std=_init_std(1.0),
                    std_type=_STD_TYPE,
                ),
                rnn_type=_ppo_rnn_type,
                rnn_hidden_dim=_rnn_hidden,
                rnn_num_layers=_rnn_layers,
            ),
            critic=RslRlRNNModelCfg(
                class_name="RNNModel",
                hidden_dims=eval(str(_p("critic_hidden_dims", "[128, 64, 32]"))),
                activation=str(_p("activation", "elu")),
                obs_normalization=bool(_p("unitport_obs_normalization", False)),
                rnn_type=_ppo_rnn_type,
                rnn_hidden_dim=_rnn_hidden,
                rnn_num_layers=_rnn_layers,
            ),
        )
    elif _ppo_rnn_type in ("gru", "lstm"):
        # Legacy (<=2.3) runner: combined recurrent policy cfg. Probe the known
        # class name and FAIL LOUD if absent — never silently emit a
        # feed-forward MLP under a recurrent canvas (§8).
        _RecurrentCfg = None
        try:
            from isaaclab_rl.rsl_rl.rl_cfg import (
                RslRlPpoActorCriticRecurrentCfg as _RecurrentCfg,
            )
        except Exception:
            try:
                from isaaclab_rl.rsl_rl import (
                    RslRlPpoActorCriticRecurrentCfg as _RecurrentCfg,
                )
            except Exception:
                _RecurrentCfg = None
        if _RecurrentCfg is None:
            raise RuntimeError(
                f"[il_train_launcher] il_policy_network.rnn_type={_ppo_rnn_type!r} "
                f"selects a recurrent PPO policy, but the installed rsl_rl / "
                f"isaaclab_rl exposes no recognised recurrent actor-critic cfg "
                f"(RslRlPpoActorCriticRecurrentCfg). 缺口① R1: confirm the recurrent "
                f"cfg class for this rsl_rl version and wire it here, or use the AMP "
                f"training path (vendored ActorCriticRecurrent). Refusing to "
                f"silently emit a feed-forward MLP."
            )
        if _p("unitport_obs_normalization", False):
            raise ValueError("policy_normalizer_config_unsupported: normalized observations need Isaac Lab >= 2.4 "
                             "(RslRlRNNModelCfg.obs_normalization); this trainer image is older")
        agent_cfg = RslRlOnPolicyRunnerCfg(
            seed=int(_p("seed", 42)),
            num_steps_per_env=int(_p("num_steps_per_env", 24)),
            max_iterations=int(_p("max_iterations", 1500)),
            save_interval=int(_p("save_interval", 100)),
            experiment_name="unitport_custom",
            run_name="",
            algorithm=_algo_cfg,
            policy=_RecurrentCfg(
                class_name="ActorCriticRecurrent",
                init_noise_std=_init_std(1.0),
                noise_std_type=_STD_TYPE,
                actor_hidden_dims=eval(str(_p("actor_hidden_dims", "[128, 64, 32]"))),
                critic_hidden_dims=eval(str(_p("critic_hidden_dims", "[128, 64, 32]"))),
                activation=str(_p("activation", "elu")),
                rnn_type=_ppo_rnn_type,
                # NB: rsl_rl's cfg field is ``rnn_hidden_dim`` (verified against
                # Engines/isaac_lab RslRlPpoActorCriticRecurrentCfg) — NOT
                # rnn_hidden_size. The canvas/node param is rnn_hidden_size.
                rnn_hidden_dim=int(_p("rnn_hidden_size", 256)),
                rnn_num_layers=int(_p("rnn_num_layers", 1)),
            ),
        )
    elif _has_mlp_model_cfg:
        # New-style: separate actor/critic model configs (Isaac Lab >= 2.4)
        agent_cfg = RslRlOnPolicyRunnerCfg(
            seed=int(_p("seed", 42)),
            num_steps_per_env=int(_p("num_steps_per_env", 24)),
            max_iterations=int(_p("max_iterations", 1500)),
            save_interval=int(_p("save_interval", 100)),
            experiment_name="unitport_custom",
            run_name="",
            algorithm=_algo_cfg,
            actor=RslRlMLPModelCfg(
                class_name="MLPModel",
                hidden_dims=eval(str(_p("actor_hidden_dims", "[128, 64, 32]"))),
                activation=str(_p("activation", "elu")),
                obs_normalization=bool(_p("unitport_obs_normalization", False)),
                distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(
                    init_std=_init_std(1.0),
                    std_type=_STD_TYPE,
                ),
            ),
            critic=RslRlMLPModelCfg(
                class_name="MLPModel",
                hidden_dims=eval(str(_p("critic_hidden_dims", "[128, 64, 32]"))),
                activation=str(_p("activation", "elu")),
                obs_normalization=bool(_p("unitport_obs_normalization", False)),
            ),
        )
    else:
        # Legacy: combined policy config (Isaac Lab <= 2.3)
        if _p("unitport_obs_normalization", False):
            raise ValueError("policy_normalizer_config_unsupported: normalized observations need Isaac Lab >= 2.4 "
                             "(RslRlMLPModelCfg.obs_normalization); this trainer image is older")
        from isaaclab_rl.rsl_rl.rl_cfg import RslRlPpoActorCriticCfg
        agent_cfg = RslRlOnPolicyRunnerCfg(
            seed=int(_p("seed", 42)),
            num_steps_per_env=int(_p("num_steps_per_env", 24)),
            max_iterations=int(_p("max_iterations", 1500)),
            save_interval=int(_p("save_interval", 100)),
            experiment_name="unitport_custom",
            run_name="",
            algorithm=_algo_cfg,
            policy=RslRlPpoActorCriticCfg(
                class_name="ActorCritic",
                init_noise_std=_init_std(1.0),
                noise_std_type=_STD_TYPE,
                actor_hidden_dims=eval(str(_p("actor_hidden_dims", "[128, 64, 32]"))),
                critic_hidden_dims=eval(str(_p("critic_hidden_dims", "[128, 64, 32]"))),
                activation=str(_p("activation", "elu")),
            ),
        )

    if args_cli.max_iterations is not None:
        agent_cfg.max_iterations = args_cli.max_iterations

    # Log directory
    if args_cli.log_dir:
        log_dir = args_cli.log_dir
    else:
        experiment_name = getattr(agent_cfg, "experiment_name", "unitport")
        log_root = os.path.abspath(os.path.join("logs", "rsl_rl", experiment_name))
        log_dir = os.path.join(log_root, datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

    os.makedirs(log_dir, exist_ok=True)
    env_cfg.log_dir = log_dir
    print(f"[INFO] Logging experiment in directory: {log_dir}")

    # debug_vis policy:
    #
    # In **headless** mode there is no viewport to render markers into, so
    # leaving any debug_vis True wastes GPU memory on VisualizationMarkers
    # that nobody sees.  Wholesale disable everything.
    #
    # In **non-headless** mode the user explicitly wants visual feedback.
    # The most informative marker is Isaac Lab's built-in velocity command
    # visualizer (UniformVelocityCommandCfg.debug_vis=True): it spawns a
    # green arrow showing the **commanded** base velocity and a blue
    # arrow showing the **current** base velocity, both attached above
    # each robot.  We surgically re-enable that one term and leave the
    # rest off — wholesale enabling sometimes triggers SDK material spawn
    # failures on observation_manager terms that were never designed for
    # visualisation.
    if args_cli.headless:
        for attr_name in dir(env_cfg):
            sub = getattr(env_cfg, attr_name, None)
            if sub is None or isinstance(sub, (str, int, float, bool)):
                continue
            if hasattr(sub, "debug_vis"):
                try:
                    sub.debug_vis = False
                except Exception:
                    pass
            for term_name in dir(sub):
                term = getattr(sub, term_name, None)
                if term is not None and hasattr(term, "debug_vis"):
                    try:
                        term.debug_vis = False
                    except Exception:
                        pass
    else:
        # Enable the velocity-command direction arrows over each robot.
        # Other debug visualisers stay off for SDK-stability reasons.
        try:
            env_cfg.commands.base_velocity.debug_vis = True
            print("[UnitPort] Enabled velocity command debug arrows "
                  "(green=goal, blue=current) on each robot.")
        except Exception as exc:
            print(f"[UnitPort] Could not enable velocity command "
                  f"debug arrows: {exc}")

    # ── RSI (Reference State Initialization) ──
    # Override the robot's default joint positions with a reference motion
    # frame so the env resets into the reference pose instead of the stock
    # standing pose. Accelerates AMP convergence (APEX, Peng 2022).
    #
    # The clip's flat joint array is routed through the IR layer:
    #
    #   clip[i] → QUADRUPED_CLIP_IR_ROLES[i] → BodyIRMapper.get(role).body
    #           → body + "_joint" → env_cfg.scene.robot.init_state.joint_pos
    #
    # All robot-specific naming (Go2 "FL_hip" vs A1 "FL_hip" vs H1 knee) is
    # resolved by the Robot node's body_mapping, serialized into
    # --unitport_body_mapping. No positional-index hacks.
    _rsi_mode = str(getattr(args_cli, "unitport_init_pose_mode", "default")).strip().lower()
    _rsi_prob = float(getattr(args_cli, "unitport_rsi_prob", 1.0))
    _rsi_sample_mode = str(getattr(args_cli, "unitport_rsi_sample_mode", "frame_0")).strip().lower()
    _body_mapping_b64 = str(getattr(args_cli, "unitport_body_mapping", "") or "")
    _active_format = str(getattr(args_cli, "unitport_active_format", "") or "").upper()
    _joint_names_by_ir_b64 = str(getattr(args_cli, "unitport_joint_names_by_ir", "") or "")
    import base64, json as _json
    from application.training.amp.obs_terms import set_motion_address_maps
    _motion_maps_encoded = str(getattr(args_cli, 'unitport_motion_address_maps', '') or '')
    _motion_maps = _json.loads(base64.b64decode(_motion_maps_encoded).decode('utf-8')) if _motion_maps_encoded else {}
    _actual_ira_execution = getattr(getattr(env_cfg.actions, 'joint_pos', None), 'ira_execution', None)
    if _actual_ira_execution is not None and str(args_cli.unitport_algorithm).upper() == 'AMP_PPO' and not _motion_maps:
        raise ValueError('Addressed AMP training requires compiler-frozen reviewed motion address maps')
    set_motion_address_maps(_motion_maps, _actual_ira_execution)
    from application.training.amp.obs_terms import set_package_joint_columns
    _package_columns_encoded = str(getattr(args_cli, 'unitport_amp_motion_columns', '') or '')
    _package_columns = (_json.loads(base64.b64decode(_package_columns_encoded).decode('utf-8'))
                        if _package_columns_encoded else None)
    set_package_joint_columns(_package_columns)
    if _motion_maps:
        from pathlib import Path as _MotionPath
        _MotionPath(log_dir, 'motion_address_maps.json').write_text(_json.dumps(_motion_maps, indent=2), encoding='utf-8')

    # Stage 4: register the per-format IR→joint-name table with the AMP
    # obs/RSI permutation resolver so robots whose USD naming diverges
    # from Unitree convention (Spot fl_hy/fl_kn, ...) build the canonical
    # permutation correctly. Safe no-op when the table is absent: the
    # resolver falls back to the legacy {leg}_{slot}_joint pattern.
    _joint_names_by_ir_for_perm = {}
    if _joint_names_by_ir_b64:
        try:
            import base64, json as _json
            from application.training.amp.obs_terms import (
                set_canonical_joint_perm_override,
            )
            _joint_names_by_ir_for_perm = _json.loads(
                base64.b64decode(_joint_names_by_ir_b64).decode("utf-8")
            )
            set_canonical_joint_perm_override(_joint_names_by_ir_for_perm)
            print(f"[UnitPort] canonical joint perm override registered "
                  f"({len(_joint_names_by_ir_for_perm)} IR roles, "
                  f"active_format={_active_format or '(none)'})")
        except Exception as exc:
            raise ValueError("Failed to register the canvas IR joint mapping") from exc

    # RSI also benefits PPO-from-scratch runs whose canvas wires a
    # training_motion node with motion clips — used to be AMP_PPO-only,
    # which silently dropped the canvas selection for any PPO training
    # that wanted to warm-start episodes from a reference pose.
    if _rsi_mode == "reference_frame_0":
        _motion_paths = [
            p.strip() for p in str(args_cli.unitport_amp_motion_files).split(",")
            if p.strip()
        ]
        _applied = False
        if not _motion_paths:
            print("[UnitPort] RSI: no motion files — skipped.")
        elif not _joint_names_by_ir_b64 and not _body_mapping_b64:
            print("[UnitPort] RSI: no IR-role joint table — cannot route "
                  "clip joints through IR layer. Skipped.")
        else:
            try:
                import base64, json as _json
                from application.training.motion.loaders import get_loader
                from application.training.isaac_lab.reference_state_init import (
                    build_joint_pos_dict, RSIMappingError,
                )

                # Stage 4: prefer the per-format IR-role → joint name
                # table from --unitport_joint_names_by_ir. Legacy
                # --unitport_body_mapping is kept for backwards-compat
                # with subprocess invocations still pinned to the old
                # body+suffix path (mid-rollout safety).
                joint_names_by_ir = None
                if _joint_names_by_ir_b64:
                    joint_names_by_ir = _json.loads(
                        base64.b64decode(_joint_names_by_ir_b64).decode("utf-8")
                    )
                elif _body_mapping_b64:
                    # Legacy: derive {ir_role: joint_name} by body+"_joint"
                    # suffix from the old body_mapping payload.
                    from application.training.body_ir import BodyIRMapper
                    body_mapping_dict = _json.loads(
                        base64.b64decode(_body_mapping_b64).decode("utf-8")
                    )
                    mapper = BodyIRMapper.from_dict(body_mapping_dict)
                    joint_names_by_ir = {}
                    for role in mapper.roles:
                        if role.body:
                            joint_names_by_ir[role.role_id] = f"{role.body}_joint"
                    print("[UnitPort] RSI: using legacy body+suffix joint-name "
                          "derivation (no --unitport_joint_names_by_ir provided)")

                # A MotionPackage first clip is its motion.npz, read against the manifest the compile froze.
                _rsi_manifests = _amp_motion_manifests(args_cli, len(_motion_paths))
                _rsi_manifest = _rsi_manifests[0] if _rsi_manifests else None
                _loader = (get_loader("unitport_motion", manifest=_rsi_manifest) if _rsi_manifest is not None
                           else get_loader("amp_legged_gym"))
                # loader.load returns a ReferenceMotionContract; RSI
                # seeds env init_state from the wrapped MotionClip's
                # frame 0. target_sku / target_family are required
                # keyword-only; both come from the subprocess CLI
                # (canvas SKU + primary family slug travelled across
                # via --unitport_robot_sku / --unitport_robot_family).
                _first_clip = _loader.load(
                    _motion_paths[0],
                    target_sku=str(args_cli.unitport_robot_sku),
                    target_family=str(args_cli.unitport_robot_family),
                ).clip

                # If the first clip is a segment, slice it so RSI "frame 0" is
                # the segment's start, not the parent file's frame 0.
                _rsi_ranges = _parse_motion_ranges(
                    getattr(args_cli, "unitport_amp_motion_ranges", ""),
                    len(_motion_paths),
                )
                if _first_clip is not None and _rsi_ranges[0] is not None:
                    _lo, _hi = _rsi_ranges[0]
                    _first_clip = _first_clip.subrange(_lo, _hi)

                _jp = getattr(_first_clip, "joint_pos", None) if _first_clip else None
                if _jp is None:
                    print("[UnitPort] RSI: clip has no joint_pos, skipped.")
                else:
                    _frame = _jp[0]  # (num_joints,)
                    # Clip's own ir_roles take precedence over the global
                    # default (lets a non-quadruped clip carry its own
                    # layout in metadata['ir_roles']).
                    clip_roles = getattr(_first_clip, "ir_roles", None)
                    if _rsi_manifest is not None:
                        # A package's columns are robot joints: the compile-resolved names, or the address map's.
                        _rsi_columns = _package_columns or (_motion_maps.get("unitport_motion") or {}).get("joint_names")
                        if not _rsi_columns or len(_rsi_columns) != len(_frame):
                            raise RSIMappingError("motion package columns are not resolved for this robot")
                        joint_pos_dict = {str(n): float(v) for n, v in zip(_rsi_columns, _frame)}
                    else:
                        joint_pos_dict = build_joint_pos_dict(
                            _frame, joint_names_by_ir, clip_ir_roles=clip_roles,
                        )
                    # Replace the regex-keyed default with a per-joint dict.
                    # Specific joint names take precedence over Isaac Lab's
                    # built-in regex patterns at articulation init.
                    env_cfg.scene.robot.init_state.joint_pos = joint_pos_dict
                    print(f"[UnitPort] RSI via IR (format={_active_format or 'auto'}): "
                          f"{len(joint_pos_dict)} joints set from clip frame 0 "
                          f"(prob={_rsi_prob}, sample={_rsi_sample_mode})")
                    for jn, val in list(joint_pos_dict.items())[:6]:
                        print(f"[UnitPort] RSI:   {jn} = {val:.4f}")
                    if len(joint_pos_dict) > 6:
                        print(f"[UnitPort] RSI:   ... ({len(joint_pos_dict) - 6} more)")
                    _applied = True
            except RSIMappingError as exc:
                print(f"[UnitPort] RSI: IR mapping failed — {exc}")
            except Exception as exc:
                print(f"[UnitPort] RSI: unexpected error — {exc}. Skipped.")

        if not _applied:
            print("[UnitPort] RSI: not applied — env will use stock init pose.")

    elif _rsi_mode == "keyframe":
        # MJCF keyframe init_pose: resolve robot asset → MJCF file →
        # mujoco loads keyframe.qpos → write joint_pos dict into env_cfg.
        # Skips the 7-element root (3 pos + 4 quat) and keeps only joint
        # angles. Assumes MJCF joint names match the USD articulation
        # joint names (true for menagerie assets where USD is derived
        # from the same MJCF).
        _kf_name = str(getattr(args_cli, "unitport_init_pose_keyframe_name", "home"))
        _kf_sku = str(args_cli.unitport_robot_sku or "")
        _kf_applied = False
        if not _kf_sku:
            print("[UnitPort] keyframe init_pose: no robot_sku — skipped.")
        else:
            try:
                import mujoco
                from application.service.robot_assets import get_robot_asset_service
                from registers.robots import resolve_id as _resolve_robot_id
                _sku = _resolve_robot_id(_kf_sku) or _kf_sku
                _asset = get_robot_asset_service().resolve(_sku)
                _mjcf_path = str(_asset.mjcf_path) if _asset and _asset.mjcf_path else ""
                if not _mjcf_path or not os.path.isfile(_mjcf_path):
                    print(
                        f"[UnitPort] keyframe init_pose: robot {_sku!r} has no "
                        f"MJCF (mjcf_path={_mjcf_path!r}); skipped.",
                        flush=True,
                    )
                else:
                    _mj_model = mujoco.MjModel.from_xml_path(_mjcf_path)
                    _key_id = mujoco.mj_name2id(
                        _mj_model, mujoco.mjtObj.mjOBJ_KEY, _kf_name,
                    )
                    if _key_id < 0:
                        print(
                            f"[UnitPort] keyframe init_pose: keyframe "
                            f"{_kf_name!r} not in {_mjcf_path}; skipped.",
                            flush=True,
                        )
                    else:
                        _qpos = _mj_model.key_qpos[_key_id]
                        _joint_pos_dict = {}
                        for _ji in range(_mj_model.njnt):
                            _jname = mujoco.mj_id2name(
                                _mj_model, mujoco.mjtObj.mjOBJ_JOINT, _ji,
                            )
                            _jtype = int(_mj_model.jnt_type[_ji])
                            if _jtype == int(mujoco.mjtJoint.mjJNT_FREE):
                                continue
                            _qpos_addr = int(_mj_model.jnt_qposadr[_ji])
                            _joint_pos_dict[str(_jname)] = float(_qpos[_qpos_addr])
                        if _joint_pos_dict:
                            env_cfg.scene.robot.init_state.joint_pos = _joint_pos_dict
                            print(
                                f"[UnitPort] keyframe init_pose: loaded "
                                f"{_kf_name!r} ({len(_joint_pos_dict)} joints) "
                                f"from {_mjcf_path}",
                                flush=True,
                            )
                            _kf_applied = True
            except ImportError:
                print(
                    "[UnitPort] keyframe init_pose: mujoco not installed in "
                    "Isaac venv; skipped.",
                    flush=True,
                )
            except Exception as _kf_exc:
                print(
                    f"[UnitPort] keyframe init_pose: failed ({_kf_exc}); "
                    "skipped.",
                    flush=True,
                )
        if not _kf_applied:
            # robot_readiness_design.md §10: a start pose that was asked for and could
            # not be applied is a refusal, never a run from the stock pose.
            raise SystemExit(
                f"[UnitPort] keyframe init_pose: the start pose {_kf_name!r} could not be "
                "applied (the line above says why). No training was started.")

    # ── A headed run needs a VISUALIZER, not just a window ──
    #
    # Isaac Lab 6 does not draw the scene because the app is not headless. It
    # draws through a *visualizer*, and `SimulationCfg.visualizer_cfgs` defaults
    # to EMPTY (`simulation_cfg.py`). `_resolve_visualizer_cfgs()` then resolves
    # to `[]`, `initialize_visualizers()` builds nothing and closes the scene
    # data provider, and the run trains normally while the window never shows
    # the robot — measured 2026-09-30 against a user report of 97 iterations
    # with no picture. Nothing in the chain said a word: the emitter never set
    # the field and this launcher never passed `--visualizer`.
    #
    # Requested here rather than at emit time because the compiler cannot know
    # whether the run will be headed; `--headless` is this launcher's argument.
    # Built directly instead of via the CLI setting so a viewport that cannot
    # load CANNOT kill the training (the `--visualizer` path raises when an
    # explicitly requested type fails). Either way it says which it got, because
    # a picture that silently never arrives is the defect being fixed.
    _viz_asked = None
    if (not args_cli.headless and hasattr(env_cfg.sim, "visualizer_cfgs")
            and not getattr(env_cfg.sim, "visualizer_cfgs", None)):
        try:
            import importlib as _viz_importlib

            _viz_mod = _viz_importlib.import_module("isaaclab_visualizers.kit")
            env_cfg.sim.visualizer_cfgs = [_viz_mod.KitVisualizerCfg()]
            _viz_asked = "kit"
        except Exception as _viz_exc:
            print(
                "[UnitPort][train] Headed run, but no viewport can be requested: "
                f"isaaclab_visualizers.kit would not load ({_viz_exc}). Training "
                "will run with nothing drawn.",
                flush=True,
            )

    # Newton corrections measured in this repo (newton_compat.py); named in the log so a
    # run says which physics it got. robot_readiness_design.md section 11.
    from application.training.isaac_lab.newton_compat import apply as _newton_compat
    _newton_fixed = _newton_compat()
    if _newton_fixed:
        print(f"[UnitPort][train] Newton corrections installed: {', '.join(_newton_fixed)}", flush=True)
    # Reference clips (BeyondMimic / Mimic) read the launch's motion channel while the env is built; sys.argv
    # holds only Hydra's leftovers since section 1, so the parsed values are handed over here.
    from application.training.isaac_lab.reference_clips import set_launch_motion_files as _set_motion_channel
    _set_motion_channel(args_cli.unitport_reference_motion_files, args_cli.unitport_reference_motion_ranges,
                        args_cli.unitport_robot_sku)
    # The run directory: Mimic writes the reference timeline the policy trained against there (deploy reference).
    from application.training.isaac_lab.reference_clips import set_run_dir as _set_reference_run_dir
    _set_reference_run_dir(log_dir)
    # Keep the validated source layers alive while the spawner references them.
    _robot_usd_stage = _preflight_robot_usd(env_cfg)
    # Create environment
    _video_by_env = bool(args_cli.video) and not _il_compat.is_il2()
    if _video_by_env:
        from isaaclab_rl.entrypoints.common import apply_video_recording as _apply_video
        _apply_video(env_cfg, log_dir, args_cli, subdir="train")
    # A hierarchical run: the frozen lower policy its action term executes (frozen_policy_runtime).
    from application.training.isaac_lab import frozen_policy_runtime as _up_frozen
    if args_cli.unitport_frozen_policies:
        _up_frozen.bind(_up_frozen.parse_paths(args_cli.unitport_frozen_policies))
    env = gym.make(task_name, cfg=env_cfg,
                   render_mode="rgb_array" if args_cli.video and not _video_by_env else None)
    del _robot_usd_stage
    # One world whose physics went non-finite is reset and kept out of the batch instead of poisoning the
    # policy; counted under [UnitPort][NONFINITE] (nonfinite_guard.py, navigation_design.md §5.1.1 row a').
    from application.training.isaac_lab import nonfinite_guard as _nonfinite_guard
    _nonfinite_guard.install(env)
    if _up_frozen.write_record(os.path.join(log_dir, "params")):
        print(f"[UnitPort][FROZEN] {json.dumps(_up_frozen.measured())}", flush=True)

    # Say what was actually BUILT, not what was asked for. `initialize_visualizers`
    # logs and continues when a visualizer fails, so asking is not getting, and a
    # picture that silently never arrives is the defect this reports on.
    if _viz_asked is not None:
        try:
            _viz_live = [type(v).__name__ for v in env.unwrapped.sim.visualizers]
        except Exception:
            _viz_live = None
        if _viz_live:
            print(f"[UnitPort][train] Headed run: drawing through {_viz_live}.", flush=True)
        else:
            print(
                f"[UnitPort][train] Headed run asked for the {_viz_asked!r} visualizer "
                "and Isaac Lab built none, so the window will stay empty while training "
                "runs. The Isaac Lab log above says why it could not be created.",
                flush=True,
            )

    # ── Joint-order probe (--unitport_dump_joint_order) ──
    # Build-and-inspect ONLY: print the live PhysX articulation joint order
    # (= the policy's true action order, the order JointPositionAction's ".*"
    # resolves to) next to the registry's dumped USD order, persist the
    # sidecar, then exit WITHOUT training. Confirms/audits the X≠live
    # joint-scramble that silently mis-orders deploy bundles.
    if getattr(args_cli, "unitport_dump_joint_order", False):
        try:
            from application.training.isaac_lab.joint_order_capture import (
                resolve_articulation_joint_order, write_joint_order_sidecar,
            )
            try:
                env.reset()
            except Exception:
                pass
            payload = resolve_articulation_joint_order(env)
            live_names = payload.get("joint_names") or []
            sku = str(getattr(args_cli, "unitport_robot_sku", "") or "")
            registry_usd: list = []
            live_ir_roles: list = []
            try:
                from registers.robots import get_robot_spec
                spec = get_robot_spec(sku) if sku else None
                if spec is not None:
                    registry_usd = list(spec.joint_ir_roles_for("USD"))
                    name_to_role = (
                        spec.joints_role_map_for("USD")
                        or spec.joints_role_map_for("MJCF")
                    )
                    live_ir_roles = [name_to_role.get(n, "?") for n in live_names]
            except Exception as _rex:
                print(f"[UnitPort][JOINTORDER] registry lookup failed: {_rex}", flush=True)
            try:
                _sidecar_path = write_joint_order_sidecar(log_dir, payload)
            except Exception as _wex:
                _sidecar_path = f"<write failed: {_wex}>"
            _match = (live_ir_roles == registry_usd) if registry_usd else None
            print("[UnitPort][JOINTORDER] ===== live articulation joint-order probe =====", flush=True)
            print(f"[UnitPort][JOINTORDER] sku           : {sku}", flush=True)
            print(f"[UnitPort][JOINTORDER] source        : {payload.get('source')}", flush=True)
            print(f"[UnitPort][JOINTORDER] live names    : {live_names}", flush=True)
            print(f"[UnitPort][JOINTORDER] live IR roles : {live_ir_roles}", flush=True)
            print(f"[UnitPort][JOINTORDER] registry USD  : {registry_usd}", flush=True)
            print(f"[UnitPort][JOINTORDER] live == registry USD ? {_match}", flush=True)
            if _match is False:
                print(
                    "[UnitPort][JOINTORDER] >>> MISMATCH: the dumped USD (prim) "
                    "order differs from the LIVE PhysX articulation order — "
                    "bundles for this SKU were silently mis-ordered. The fix "
                    "orders the bundle by the LIVE order, captured at train time. "
                    "NOTE: re-Dumping will NOT change the registry order (the dump "
                    "reads the USD file's prim-authoring order via stage.Traverse, "
                    "NOT a live PhysX articulation) — the train-time capture is "
                    "the authoritative source.",
                    flush=True,
                )
            print(f"[UnitPort][JOINTORDER] sidecar       : {_sidecar_path}", flush=True)
            print("[UnitPort][JOINTORDER] ===============================================", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[UnitPort][JOINTORDER][ABORT] probe failed: {exc}", flush=True)
            import traceback
            traceback.print_exc()
        sys.stdout.flush()
        os._exit(0)

    # Video recording
    if args_cli.video and not _video_by_env:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    start_time = time.time()

    # Wrap for RSL-RL + create runner. Two mutually-exclusive paths:
    #
    #   PPO branch      (default, zero regression):
    #       env = RslRlVecEnvWrapper(env, ...)
    #       runner = OnPolicyRunner(env, agent_dict, ...)
    #
    #   AMP_PPO branch  (phase_3 of AMP_design.yaml §4.amp_backend):
    #       env = AmpRslRlVecEnvWrapper(env, num_amp_obs=..., ...)
    #       runner = AMPOnPolicyRunner(env, train_cfg, amp_data, ...)
    #
    # The AMP classes and vendored runner are imported lazily — module
    # imports of this file in the main venv (tests) never touch them.
    clip_actions = getattr(agent_cfg, "clip_actions", 1.0)

    agent_dict = agent_cfg.to_dict() if hasattr(agent_cfg, "to_dict") else vars(agent_cfg)
    # LDR-7 (sensors_design.md Part 3): CNN-encoded LiDAR images. The compiler names the image
    # groups per observation set (unitport_obs_groups) and their encoders (unitport_cnn_cfg); a set
    # holding an image group is built as rsl_rl CNNModel, every other set stays MLPModel.
    _up_obs_groups = _p("unitport_obs_groups", None)
    _up_cnn_cfg = _p("unitport_cnn_cfg", None)
    if _up_cnn_cfg:
        if args_cli.unitport_algorithm == "AMP_PPO":
            raise ValueError("[il_train_launcher] a CNN LiDAR encoder runs under PPO only; the AMP runner "
                             "builds its own MLP actor-critic. Set the encoder to MLP or train with PPO.")
        agent_dict["obs_groups"] = {k: list(v) for k, v in dict(_up_obs_groups).items()}
        for _scope in ("actor", "critic"):
            _imgs = [g for g in agent_dict["obs_groups"].get(_scope, []) if g in _up_cnn_cfg]
            if _imgs and isinstance(agent_dict.get(_scope), dict):
                agent_dict[_scope]["class_name"] = "CNNModel"
                agent_dict[_scope]["cnn_cfg"] = {g: dict(_up_cnn_cfg[g]) for g in _imgs}
        print(f"[UnitPort] CNN encoders: obs_groups={agent_dict['obs_groups']}", flush=True)
    _policy_interface = getattr(env_cfg, "unitport_policy_interface", None)
    _policy_capabilities = getattr(env_cfg, "unitport_policy_interface_capabilities", [])
    _policy_required = bool(_policy_capabilities) or bool(getattr(env_cfg, "unitport_policy_interface_required", False))
    for _group in vars(env_cfg.observations).values():
        if hasattr(_group, "__dict__"):
            for _term in vars(_group).values():
                if getattr(getattr(_term, "func", None), "__name__", "") == "_unitport_task_target_band":
                    _policy_required = True
    if _policy_required:
        if _policy_interface is None:
            raise ValueError("policy_interface_missing")
        for _scope in ("actor", "critic"):
            if _scope in agent_dict and agent_dict[_scope].get("obs_normalization") is not _p("unitport_obs_normalization", None):
                raise ValueError("policy_normalizer_config_mismatch")
    # MLPModel only accepts: hidden_dims, activation, obs_normalization, distribution_cfg.
    # RNNModel (recurrent PPO, class_name="RNNModel") ALSO carries rnn_type /
    # rnn_hidden_dim / rnn_num_layers — those MUST survive this strip or rsl_rl's
    # RNNModel silently falls back to its own defaults (LSTM / hidden 256 / 1
    # layer), discarding the canvas's il_policy_network.rnn_type & rnn_hidden_size
    # (§8: a configured GRU/64 policy would then train as a DIFFERENT net — and a
    # later deploy that trusts the canvas spec would build a mismatched hidden
    # state). Strip per class_name so each model keeps exactly its own fields.
    _MLPMODEL_KEYS = {"hidden_dims", "activation", "obs_normalization", "distribution_cfg", "class_name"}
    _RNNMODEL_KEYS = _MLPMODEL_KEYS | {"rnn_type", "rnn_hidden_dim", "rnn_num_layers"}
    _CNNMODEL_KEYS = _MLPMODEL_KEYS | {"cnn_cfg"}
    for _model_key in ("actor", "critic"):
        if _model_key in agent_dict and isinstance(agent_dict[_model_key], dict):
            _cls = str(agent_dict[_model_key].get("class_name", "")).strip()
            _allow = _RNNMODEL_KEYS if _cls == "RNNModel" else _CNNMODEL_KEYS if _cls == "CNNModel" else _MLPMODEL_KEYS
            _kept = {k: v for k, v in agent_dict[_model_key].items() if k in _allow}
            # A recurrent model that lost its rnn fields would silently train as
            # rsl_rl's default LSTM/256 — fail loud rather than ship the wrong net.
            if _cls == "RNNModel" and "rnn_type" not in _kept:
                raise RuntimeError(
                    f"[il_train_launcher] {_model_key} class_name='RNNModel' but no "
                    f"rnn_type survived cfg sanitisation — would silently train as "
                    f"rsl_rl's default LSTM/256 instead of the canvas recurrent net. "
                    f"Refusing (CLAUDE.md §8)."
                )
            agent_dict[_model_key] = _kept
    # LDR-8c (sensors_design.md §22 continuation 11): a teacher-student run. The compiled plan names the student's
    # (actor), the teacher's and the critic's observation groups; the learner builds its own actor (cts_ppo).
    _up_cts = _p("unitport_cts", None)
    if _up_cts:
        from application.training import cts_plan as _CTS
        if args_cli.unitport_algorithm != "PPO":
            raise ValueError("[il_train_launcher] teacher-student training runs under PPO only")
        if not isinstance(agent_dict.get("actor"), dict) or not isinstance(agent_dict.get("critic"), dict):
            raise ValueError("[il_train_launcher] teacher-student training needs separate actor and critic model "
                             "configs (Isaac Lab >= 2.4 or the shipped rsl_rl config)")
        if str(agent_dict["actor"].get("class_name", "")).strip() == "RNNModel":
            raise ValueError("[il_train_launcher] teacher-student training needs a feed-forward policy; "
                             "set the policy network's recurrent layer to none")
        _up_cts = _CTS.check_plan(_up_cts)
        agent_dict["obs_groups"] = {k: list(v) for k, v in _up_cts["obs_groups"].items()}
        agent_dict["actor"] = {k: v for k, v in agent_dict["actor"].items() if k in _MLPMODEL_KEYS}
        agent_dict["actor"]["class_name"] = "MLPModel"
        _crit_imgs = [g for g in agent_dict["obs_groups"]["critic"] if g in _up_cts["cnn_cfg"]]
        agent_dict["critic"] = {k: v for k, v in agent_dict["critic"].items() if k in _MLPMODEL_KEYS}
        agent_dict["critic"]["class_name"] = "CNNModel" if _crit_imgs else "MLPModel"
        if _crit_imgs:
            agent_dict["critic"]["cnn_cfg"] = {g: dict(_up_cts["cnn_cfg"][g]) for g in _crit_imgs}
        print(f"[UnitPort][CTS] teacher-student: obs_groups={agent_dict['obs_groups']} "
              f"share={_up_cts['student_env_ratio']} warmup={_up_cts['warmup']}", flush=True)
    from application.training.amp.utils.torch_bridge import torch_device
    device = torch_device(getattr(agent_cfg, "device", "cuda:0"))

    if args_cli.unitport_algorithm == "AMP_PPO":
        print("[UnitPort] AMP_PPO runner active", flush=True)

        # ── Load expert motion data via phase_2 loaders ──
        from application.training.amp.data_provider import (
            build_amp_data_from_files,
            build_rsi_pool,
        )
        from application.training.amp.mdp_events import register_rsi_pool, set_owned_items
        # Composite pipeline (training_pipeline_design.md §4.4 item 1): reference starts only on the AMP member's
        # own categories. None outside a composite, so every other run resets exactly as before.
        set_owned_items(_p("amp_owned_items", None))
        from application.training.amp.wrappers.amp_rsl_rl_vec_env_wrapper import (
            AmpRslRlVecEnvWrapper,
        )
        from application.training.amp.runners.amp_on_policy_runner import (
            AMPOnPolicyRunner,
        )
        from application.training.amp.joint_alignment import (
            verify_alignment,
            dump_alignment_report,
            AmpObsAlignmentError,
        )

        motion_paths = [
            p.strip() for p in str(args_cli.unitport_amp_motion_files).split(",")
            if p.strip()
        ]
        if not motion_paths:
            print(
                "[UnitPort][ABORT] --unitport_algorithm=AMP_PPO requires at "
                "least one motion file via --unitport_amp_motion_files.",
                flush=True,
            )
            sys.exit(4)

        # Per-file frame sub-ranges (segments). Positionally aligned to
        # motion_paths; None = whole file. Fail-loud on a malformed/misaligned
        # arg rather than training on the wrong frames.
        try:
            motion_ranges = _parse_motion_ranges(
                getattr(args_cli, "unitport_amp_motion_ranges", ""),
                len(motion_paths),
            )
        except ValueError as _rng_exc:
            print(f"[UnitPort][ABORT] {_rng_exc}", flush=True)
            sys.exit(4)
        if any(r is not None for r in motion_ranges):
            print(
                f"[UnitPort][AMP] motion segments (lo:hi inclusive, '-'=whole): "
                f"{motion_ranges}",
                flush=True,
            )

        # Parse canvas-side label overrides
        _label_overrides = {}
        _raw_labels = str(getattr(args_cli, "unitport_amp_task_labels", "") or "")
        if _raw_labels:
            try:
                _label_overrides = json.loads(_raw_labels)
                if not isinstance(_label_overrides, dict):
                    _label_overrides = {}
            except Exception:
                _label_overrides = {}

        # The AMP obs term list is resolved APP-SIDE (isaac_lab/config.py,
        # which runs in .venv311 with registers + PyQt6) and threaded in via
        # --unitport_amp_obs_fields. This Kit launcher MUST NOT import
        # registers.amp_obs_templates: registers/__init__ pulls unitport_sdk →
        # logger → PyQt6, which is absent in the Isaac Kit venv, so the import
        # raises ModuleNotFoundError and kills the run before training. The
        # same threaded list flows into both the motion-data builder (expert
        # side, via MotionAmpData) and the env-side AMP obs extractor below, so
        # the discriminator's expert and policy distributions share field order.
        _user_obs_fields = str(getattr(args_cli, "unitport_amp_obs_fields", "") or "").strip()
        if not _user_obs_fields:
            print(
                "[UnitPort][ABORT] --unitport_amp_obs_fields is empty. The "
                "app-side launcher builder (isaac_lab/config.py) must resolve "
                "the AMP obs template (canvas discriminator override or the "
                "robot family default) and pass it explicitly — the Kit "
                "launcher cannot import registers (no PyQt6 in the Isaac venv).",
                flush=True,
            )
            sys.exit(4)
        amp_term_names = [
            t.strip() for t in _user_obs_fields.split(",") if t.strip()
        ]
        print(
            f"[UnitPort][AMP] obs fields (resolved app-side, threaded via "
            f"--unitport_amp_obs_fields): {amp_term_names}",
            flush=True,
        )

        # Robot primary family — a plain CLI read (NO registers import; safe
        # in the Kit venv). Needed by the post-build amp_obs canonical-mapping
        # preflight further below (preflight_canonical_mapping(env, family=…)).
        _family = str(args_cli.unitport_robot_family or "")
        if not _family:
            print(
                "[UnitPort][ABORT] --unitport_robot_family is empty; the "
                "amp_obs canonical-mapping preflight needs the family slug "
                "(e.g. 'quadruped' for Go2, 'humanoid' for H1). The app-side "
                "builder threads it via --unitport_robot_family.",
                flush=True,
            )
            sys.exit(4)

        amp_data = build_amp_data_from_files(
            motion_paths,
            transition_dt=float(args_cli.unitport_amp_transition_dt),
            robot_sku=str(args_cli.unitport_robot_sku),
            robot_family=str(args_cli.unitport_robot_family),
            term_names=amp_term_names,
            device=device,
            # format_id omitted → per-file detection by extension
            # (amp_legged_gym .txt for Go2, lafan_unitree_g1 .csv for G1, …).
            ranges=motion_ranges,
            manifests=_amp_motion_manifests(args_cli, len(motion_paths)),
            foot_frames=getattr(_cfg_mod, "UNITPORT_AMP_FOOT_FRAMES", None),
            task_filter=str(getattr(args_cli, "unitport_amp_task_filter", "")),
            task_label_overrides=_label_overrides or None,
            ref_speed_range=(
                float(getattr(args_cli, "unitport_amp_ref_speed_min", 1.0)),
                float(getattr(args_cli, "unitport_amp_ref_speed_max", 1.0)),
            ),
        )
        print(
            f"[UnitPort] Loaded {len(motion_paths)} AMP motion clip(s), "
            f"observation_dim={amp_data.observation_dim}",
            flush=True,
        )

        # Pin the AMP obs family + (for humanoids) the canonical IR-role
        # ORDER the clip joint columns follow, BEFORE the env wrapper / obs
        # extractor / preflight run. This selects the family-keyed joint
        # permutation (quadruped 12 / humanoid N) for both the env-side AMP
        # obs readers and the RSI reset event — without it the env path
        # would fall back to the 12-joint quadruped perm and crash (or
        # mis-order) on a humanoid. The order is the loader-pinned
        # clip.ir_roles (e.g. the 29-role G1 layout); only consulted for
        # humanoid/biped families.
        from application.training.amp.obs_terms import set_amp_obs_family
        _clip_ir_roles = list(amp_data.clips[0].ir_roles) if amp_data.clips else []
        set_amp_obs_family(
            _family,
            _clip_ir_roles if _family.lower() in ("humanoid", "biped") else None,
        )
        print(
            f"[UnitPort][AMP] obs family pinned: {_family or 'quadruped(default)'}"
            + (f" (IR-role order: {len(_clip_ir_roles)} joints)"
               if _family.lower() in ("humanoid", "biped") else ""),
            flush=True,
        )

        # ── The Idle pose as a Still clip ──
        # A Still slot wired to the Robot node's Idle pose names no file: the compile routes it as a
        # `<group>#still` item whose source index lies past every delivered file, and the clip is built
        # here from the live robot, before the RSI pools and the runner read amp_data.
        _pose_items = [
            _ti for _ti in (_decode_task_items(args_cli) or [])
            if (getattr(_ti, "activation", None) or {}).get("type") == "still"
            and (getattr(_ti, "activation", None) or {}).get("pose")
        ]
        if _pose_items:
            from application.training.amp.data_provider import build_amp_data
            _band = (
                float(getattr(args_cli, "unitport_amp_ref_speed_min", 1.0)),
                float(getattr(args_cli, "unitport_amp_ref_speed_max", 1.0)),
            )
            _pose_clips = [
                _still_pose_clip(
                    env, _ti, amp_term_names,
                    getattr(_cfg_mod, "UNITPORT_AMP_FOOT_FRAMES", None),
                    float(args_cli.unitport_amp_transition_dt), _band[1],
                    amp_data.clips[0] if amp_data.clips else None,
                )
                for _ti in _pose_items
            ]
            amp_data = build_amp_data(
                list(amp_data.clips) + _pose_clips,
                transition_dt=float(args_cli.unitport_amp_transition_dt),
                term_names=amp_term_names, device=device, ref_speed_range=_band,
            )
            print(
                f"[UnitPort][AMP] Still from the Idle pose: "
                f"{[_ti.id for _ti in _pose_items]} "
                f"({_pose_clips[0].n_frames} static frames each), "
                f"observation_dim={amp_data.observation_dim}",
                flush=True,
            )

        # ── RSI (Reference-State Initialization) pool ──
        # AMP trains much faster when episodes start from a random expert
        # frame (pose + joint state + velocity) instead of a fixed default
        # pose plus uniform noise. The compiler already emits a
        # reset_from_reference_motion EventTerm wired to pool_id "default";
        # our job here is to populate that pool before env construction.
        # getattr with defaults keeps this safe if the compiler-side CLI
        # args land in a later change.
        _rsi_prob = float(getattr(args_cli, "unitport_amp_rsi_prob", 0.0) or 0.0)
        _rsi_n_frames = int(getattr(args_cli, "unitport_amp_rsi_n_frames", 20000) or 20000)
        if _rsi_prob > 0.0:
            _random_start_phase = not bool(
                getattr(args_cli, "unitport_amp_no_random_start_phase", False)
            )
            _rsi_pool = build_rsi_pool(
                amp_data.clips,
                n_frames=_rsi_n_frames,
                random_start_phase=_random_start_phase,
            )
            register_rsi_pool("default", _rsi_pool)
            # ── ONE POOL PER MOVEMENT ──────────────────────────────────────
            # The whole-clip pool above stays registered for the unconditioned
            # shape; a canvas that binds a clip to a movement also gets a pool
            # for THAT movement, and the reset event starts each env on the
            # reference it is about to be commanded. Drawn from one mixed pool
            # instead, 32% of the shipped Go2 pack's frames are turns and 61%
            # travel, so a fifth of all episodes began on a motion unrelated to
            # their command — with the root linear AND angular velocity written.
            #
            # The pool NAME is `rsi_pool_id(movement)` and nothing else carries
            # a table: the event looks every sampler movement up under that one
            # rule and treats "not registered" as "no reference", which is the
            # legal shape for Stand and for anything the canvas left unbound.
            from application.training.amp.mdp_events import rsi_pool_id
            from application.training.amp.tag_router import (
                partition_clips_by_task_item,
            )
            _by_item = partition_clips_by_task_item(
                amp_data.clips, _decode_task_items(args_cli) or [])
            _per_move = []
            for _tid, _clips in sorted(_by_item.items()):
                if not _clips:
                    continue
                register_rsi_pool(rsi_pool_id(_tid), build_rsi_pool(
                    _clips,
                    n_frames=max(1, _rsi_n_frames // max(1, len(_by_item))),
                    random_start_phase=_random_start_phase,
                ))
                _per_move.append(_tid)
            print(
                f"[UnitPort][AMP] RSI pool registered: {_rsi_n_frames} frames "
                f"from {len(amp_data.clips)} clips (rsi_prob={_rsi_prob}); "
                f"per-movement pools: {_per_move or 'none'}",
                flush=True,
            )
        else:
            print(
                "[UnitPort][AMP] RSI disabled (rsi_prob=0); using default reset events.",
                flush=True,
            )

        # ── Build the amp_obs extractor for the wrapper ──
        # We do NOT require the canvas's il_observation node to define a
        # dedicated ``amp_obs`` obs group — that would force every AMP
        # canvas to know about the discriminator's specific field set.
        # Instead, mirror what AMP_for_hardware's env does internally:
        # build the AMP observation directly from the robot articulation
        # data so any canvas obs config works as long as the robot has
        # the standard quadruped foot links.
        #
        # B5 (AMP fix plan): both the env extractor AND the motion
        # loader dispatch through the shared registry at
        # ``application.training.amp.obs_terms``. Previously the two
        # sides had independent hand-written concatenations that could
        # silently drift in field order, frame, or units — the most
        # common silent killer for AMP training. The registry entries
        # live at one file and either both producers stay in sync or
        # neither compiles.
        from application.training.amp.obs_terms import (
            compute_amp_obs_from_env,
            preflight_canonical_mapping,
        )

        # amp_term_names was resolved above (single dispatch point for
        # both motion-data builder and env extractor). Canvas discriminator
        # .amp_obs_fields can override per-run via --unitport_amp_obs_fields
        # (handled in the resolution block above).
        # auto_inject_ref_obs is a discriminator-level flag that, when
        # disabled, would skip the auto-injection of reference clip obs
        # into the discriminator's input. The current AMP wrapper already
        # builds both env-side and motion-side obs from the same field
        # list, so "auto-inject" is implicit; disabling it would require
        # a wrapper-side branch we have not built yet. Log so the user
        # sees the flag was received but is currently inert.
        if getattr(args_cli, "unitport_amp_no_auto_inject_ref_obs", False):
            print(
                "[UnitPort][AMP] WARNING: --unitport_amp_no_auto_inject_ref_obs "
                "received but currently inert (AMP wrapper has no opt-out "
                "branch for reference-obs injection). Effect: identical to "
                "default. Track in canvas if this needs to actually toggle.",
                flush=True,
            )

        def _amp_obs_extractor(wrapper):
            return compute_amp_obs_from_env(amp_term_names, wrapper)

        # Field order alignment (hard-mitigation for amp_obs_dim_drift).
        # Both the motion data builder (above) and the env extractor here
        # consume the same amp_term_names; the two field tuples are equal
        # by construction. Keeping verify_alignment as a belt-and-braces
        # check shields against a future refactor that re-introduces two
        # independent term-list sources.
        clip_fields = list(amp_term_names)
        env_fields = list(amp_term_names)
        # Capture each term's declared reference frame ("base"/"world_z"/
        # "joint") from the AMP obs registry so amp_alignment.json records
        # the frame contract that the RC-1/RC-2 class of bug violated
        # silently. Best-effort (a term without a registry entry would
        # already have failed obs assembly upstream).
        amp_term_frames: dict = {}
        try:
            from application.training.amp.obs_terms import get_term as _amp_get_term
            amp_term_frames = {
                _n: getattr(_amp_get_term(_n), "frame", "unspecified")
                for _n in amp_term_names
            }
        except Exception:
            amp_term_frames = {}
        try:
            verify_alignment(env_fields, clip_fields)
            dump_alignment_report(
                log_dir, env_fields, clip_fields, ok=True,
                term_frames=amp_term_frames,
            )
            print(
                f"[UnitPort] amp_obs alignment OK ({len(clip_fields)} fields; "
                f"frames={amp_term_frames})",
                flush=True,
            )
        except AmpObsAlignmentError as exc:
            dump_alignment_report(
                log_dir, env_fields, clip_fields, ok=False, error=str(exc),
                term_frames=amp_term_frames,
            )
            print(f"[UnitPort][ABORT] {exc}", flush=True)
            sys.exit(5)

        # The AMP wrapper already raises for a cooperative stop inside its own
        # step(); this subclass adds the SAME visualisation hook the PPO branch
        # gets, from the same mixin, so turning on AMP cannot be the thing that
        # silently turns off the picture.
        class _UnitPortAmpVizWrapper(_VizStepMixin, AmpRslRlVecEnvWrapper):
            pass

        env = _UnitPortAmpVizWrapper(
            env,
            clip_actions=clip_actions,
            num_amp_obs=amp_data.observation_dim,
            amp_obs_fields=clip_fields,
            amp_obs_extractor=_amp_obs_extractor,
        )

        env.unitport_amp_foot_frames = getattr(_cfg_mod, "UNITPORT_AMP_FOOT_FRAMES", None)

        # Preflight: resolve canonical joint permutation + foot ids eagerly
        # so any naming mismatch (new robot brand, renamed URDF, a newly
        # registered per-DoF term that forgot to apply the permutation)
        # aborts training at step 0 with a clear error — instead of
        # silently degenerating into disc_acc=1.00 from iter 0. Also
        # captures the asset→canonical mapping in amp_alignment.json for
        # post-mortem.
        try:
            canonical_mapping = preflight_canonical_mapping(
                env, family=_family,
            )
            dump_alignment_report(
                log_dir, env_fields, clip_fields, ok=True,
                canonical_mapping=canonical_mapping,
                term_frames=amp_term_frames,
            )
            print(
                "[UnitPort] amp_obs canonical mapping resolved: "
                f"family={canonical_mapping['family']!r} "
                f"joint_perm={canonical_mapping['canonical_joint_perm']} "
                f"foot_names={canonical_mapping['canonical_foot_names']}",
                flush=True,
            )
        except Exception as exc:
            dump_alignment_report(
                log_dir, env_fields, clip_fields, ok=False,
                error=f"canonical_mapping_failed: {exc}",
                term_frames=amp_term_frames,
            )
            print(
                f"[UnitPort][ABORT] amp_obs canonical mapping failed: {exc}",
                flush=True,
            )
            sys.exit(5)

        # Build the AMPOnPolicyRunner's nested cfg dict. Fields come
        # from AMPConfig (via agent_dict['amp_*']) plus the PPO bits
        # the vendored runner shares with OnPolicyRunner.
        # ── Decode stage schedule if provided ──
        # H0 contract: the payload is always a serialized
        # StageScheduleConfig dict (schema_version + stages + ...). Decode
        # failures and shape mismatches are fail-loud — the previous
        # silent ``except: stage_schedule_dict = None`` masked corrupt
        # base64 / JSON as "no schedule wired" and routed to the
        # single-stage path. The H0 dict guard re-checks schema_version
        # and per-stage defaults before injection.
        _stage_schedule_dict = None
        if getattr(args_cli, "unitport_stage_schedule", ""):
            import base64 as _b64
            from application.training.training_spec import (
                validate_stage_schedule_dict_h0,
            )
            _decoded = _b64.b64decode(
                args_cli.unitport_stage_schedule
            ).decode("utf-8")
            _stage_schedule_dict = json.loads(_decoded)
            if not isinstance(_stage_schedule_dict, dict):
                raise ValueError(
                    f"--unitport_stage_schedule decoded payload must be a "
                    f"dict (serialized StageScheduleConfig), got "
                    f"{type(_stage_schedule_dict).__name__}."
                )
            validate_stage_schedule_dict_h0(_stage_schedule_dict)

        # 缺口① — recurrent policy: pick the vendored ActorCriticRecurrent when
        # the il_policy_network node selected a GRU/LSTM type. The recurrent
        # params flow into the policy dict below and are consumed by
        # ActorCriticRecurrent.__init__ (ActorCritic ignores them via **kwargs).
        _rnn_type = str(_p("rnn_type", "none")).strip().lower()
        _is_recurrent = _rnn_type in ("gru", "lstm")
        amp_runner_cfg = {
            "runner": {
                "policy_class_name": (
                    "ActorCriticRecurrent" if _is_recurrent else "ActorCritic"
                ),
                "algorithm_class_name": "AMPPPO",
                "num_steps_per_env": int(_p("num_steps_per_env", 24)),
                "save_interval": int(_p("save_interval", 100)),
                # Read by `deterministic_probe.probe_plan`, which owns the
                # decision; the runner asks it every iteration.
                "probe_enabled": bool(int(getattr(args_cli, "unitport_probe_enabled", 1))),
                "probe_interval": int(getattr(args_cli, "unitport_probe_interval", 0)),
                "probe_steps": int(getattr(args_cli, "unitport_probe_steps", 500)),
                "amp_reward_coef": float(args_cli.unitport_amp_reward_coef),
                "amp_discr_hidden_dims": eval(str(_p("disc_hidden_dims", "[1024, 512]"))),
                "amp_task_reward_lerp": float(args_cli.unitport_amp_task_reward_lerp),
                "amp_lerp_schedule": args_cli.unitport_amp_lerp_schedule,
                # The Task share schedule and the plan its goals measure reads (the run's own evaluation plan).
                "amp_share_schedule": str(getattr(args_cli, "unitport_amp_share_schedule", "") or ""),
                "amp_share_eval_plan": str(getattr(args_cli, "unitport_eval_plan", "") or ""),
                "amp_num_preload_transitions": int(args_cli.unitport_amp_preload),
                # P2 circuit-breakers — discriminator + per-step reward clamp.
                "amp_discr_logit_clamp_max": float(
                    args_cli.unitport_amp_disc_logit_clamp_max
                ),
                "amp_reward_clamp_per_step": float(
                    args_cli.unitport_amp_reward_clamp_per_step
                ),
                # P0.3 — user-edited discriminator function bodies, if any.
                "amp_disc_overrides_file": str(
                    args_cli.unitport_amp_disc_overrides_file or ""
                ),
                # Composite pipeline (training_pipeline_design.md §4.4 item 1): the training items the AMP member
                # owns; every other owner's env stays out of the discriminator. None outside a composite.
                "amp_owned_items": _p("amp_owned_items", None),
            },
            "algorithm": {
                "num_learning_epochs": int(_p("num_learning_epochs", 5)),
                "num_mini_batches": int(_p("num_minibatches", 4)),
                "clip_param": float(_p("clip_param", 0.2)),
                "gamma": float(_p("discount_factor", 0.99)),
                "lam": float(_p("gae_lambda", 0.95)),
                "value_loss_coef": float(_p("value_loss_coef", 1.0)),
                "entropy_coef": float(_p("entropy_coef", 0.01)),
                "learning_rate": float(_p("learning_rate", 0.001)),
                "max_grad_norm": float(_p("max_grad_norm", 1.0)),
                "use_clipped_value_loss": True,
                "schedule": str(_p("schedule", "adaptive")),
                "desired_kl": float(_p("desired_kl", 0.01)),
                "amp_replay_buffer_size": int(args_cli.unitport_amp_replay_buffer_size),
                "amp_disc_grad_penalty": float(args_cli.unitport_amp_disc_grad_penalty),
                "amp_disc_lr": float(args_cli.unitport_amp_disc_lr),
                "amp_disc_label_smoothing": float(args_cli.unitport_amp_disc_label_smoothing),
            },
            "policy": {
                "actor_hidden_dims": eval(str(_p("actor_hidden_dims", "[512, 256, 128]"))),
                "critic_hidden_dims": eval(str(_p("critic_hidden_dims", "[512, 256, 128]"))),
                "activation": str(_p("activation", "elu")),
                "init_noise_std": _init_std(0.368),
                # P2 circuit-breaker — std clamp passed via **policy_cfg
                # to ActorCritic.__init__ (only the AMP path's vendored
                # ActorCritic accepts these; rsl_rl 2.x ignores via **kwargs).
                "std_clamp_max": float(args_cli.unitport_amp_policy_std_clamp_max),
                # 缺口① — recurrent policy params (consumed by
                # ActorCriticRecurrent.__init__; ActorCritic ignores via **kwargs).
                "rnn_type": _rnn_type,
                "rnn_hidden_size": int(_p("rnn_hidden_size", 256)),
                "rnn_num_layers": int(_p("rnn_num_layers", 1)),
            },
        }
        # Observation normalization (training_pipeline_design.md §4.4 item 2): set when a member of the run trains on
        # normalized observations (BeyondMimic). Only the feed-forward vendored ActorCritic carries the normalizer.
        if _p("unitport_obs_normalization", False) is True:
            if _is_recurrent:
                raise ValueError("policy_normalizer_config_unsupported: the recurrent AMP actor-critic has no "
                                 "observation normalizer; use a feed-forward policy network")
            amp_runner_cfg["policy"]["obs_normalization"] = True
        # Fixed critic rate / adaptive-rate bounds (training_method_panel_design.md §6.2): only the flags that are set.
        amp_runner_cfg["algorithm"].update(_unitport_lr_groups(args_cli))
        # Advantage normalization (§4.4 item 3): "grouped" normalizes per Task category (the task_mode one-hot).
        _adv_norm = str(_p("advantage_norm", "global"))
        if _adv_norm != "global":
            from application.training import advantage_norm as _AN
            amp_runner_cfg["algorithm"]["advantage_norm"] = _AN.check_mode(_adv_norm)
            amp_runner_cfg["algorithm"]["advantage_group"] = _AN.launch_group(
                env.unwrapped.observation_manager, _p("advantage_group_obs", None))

        # ── Inject stage schedule into runner config ──
        # The decoder above guarantees ``_stage_schedule_dict`` is a dict
        # (legacy list shape now fail-loud raises). The H0 guard already
        # confirmed schema_version + per-stage defaults.
        if _stage_schedule_dict is not None:
            _ckpt_strat = getattr(
                args_cli, "unitport_stage_checkpoint_strategy", "both"
            )
            amp_runner_cfg["stage_schedule"] = _stage_schedule_dict
            if "checkpoint_strategy" not in _stage_schedule_dict:
                amp_runner_cfg["stage_schedule"]["checkpoint_strategy"] = _ckpt_strat

            # Loud confirmation so the user can verify staged dispatch
            # before the runner starts. Silent schedule loss (e.g. canvas
            # missing a StageSwitchNode edge) is easy to miss.
            _sched_for_log = amp_runner_cfg.get("stage_schedule", {})
            _stages_for_log = _sched_for_log.get("stages", []) if isinstance(_sched_for_log, dict) else []
            _ver = _sched_for_log.get("version", 1) if isinstance(_sched_for_log, dict) else 1
            print(
                f"[UnitPort][STAGE] schedule DETECTED: version={_ver}, "
                f"{len(_stages_for_log)} stage(s), "
                f"total_iters={_sched_for_log.get('global_max_iterations', '?')}",
                flush=True,
            )
            for _i, _s in enumerate(_stages_for_log):
                _tp = _s.get("train_pipe", {}) if isinstance(_s, dict) else {}
                print(
                    f"[UnitPort][STAGE]   stage[{_i}] port=stage_{_s.get('stage_index', '?')} "
                    f"mode={_tp.get('training_mode', '?')} "
                    f"iters={_s.get('iterations', '?')} "
                    f"lerp={_tp.get('task_reward_lerp', '?')} "
                    f"disc_lr={_tp.get('disc_lr', '?')} "
                    f"disc_gp={_tp.get('disc_grad_penalty', '?')}",
                    flush=True,
                )
        else:
            print(
                "[UnitPort][STAGE] NO stage_schedule — running single-stage. "
                "If you wired a StageSwitchNode, check --unitport_stage_schedule.",
                flush=True,
            )

        # Decoded ONCE, above, because the RSI pools need the same list and a
        # second decode is a second answer waiting to disagree.
        _task_items_list = _decode_task_items(args_cli)

        # UnitPort curriculum (cold-start ramps) — compiled into the
        # generated config file as a module-level ``UNITPORT_CURRICULUM``
        # dict. See ``IsaacLabConfigCompiler._unitport_curriculum_cfg``.
        # Absent/empty dict = no active curriculum.
        _unitport_curriculum = {}
        if '_cfg_mod' in globals():
            _unitport_curriculum = getattr(_cfg_mod, "UNITPORT_CURRICULUM", {}) or {}
        if _unitport_curriculum:
            _enabled_dims = sorted(_unitport_curriculum.keys())
            print(
                f"[UnitPort][Curriculum] Active dimensions: {_enabled_dims}",
                flush=True,
            )

        runner = AMPOnPolicyRunner(
            env,
            train_cfg=amp_runner_cfg,
            amp_data=amp_data,
            log_dir=log_dir,
            device=device,
            task_items=_task_items_list,
            unitport_curriculum=_unitport_curriculum,
        )

        # H2 (AMP fix plan): write a UnitPort-owned run metadata file so
        # downstream tooling (bundle exporter, PolicyRunner, ONNX
        # exporter) can dispatch AMP-aware paths without having to
        # grovel around in Isaac Lab's params/agent.yaml — which lies
        # about ``class_name: OnPolicyRunner`` for AMP runs because it
        # reflects the default RslRlOnPolicyRunnerCfg dataclass rather
        # than the AMP runner that was actually instantiated.
        #
        # This file is the initial ``run.yaml`` the spec §5 talks
        # about; later phases (H1) will extend it with spec_hash, and
        # B6 will read it from the bundle exporter.
        try:
            from application.training.run_meta import (
                RUN_META_VERSION,
                write_run_meta,
            )

            run_meta = {
                "unitport_run_meta_version": RUN_META_VERSION,
                "algorithm_class": "AMP_PPO",
                "created_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
                "amp": {
                    "amp_reward_coef": float(args_cli.unitport_amp_reward_coef),
                    "task_reward_lerp": float(args_cli.unitport_amp_task_reward_lerp),
                    "share_schedule": str(getattr(args_cli, "unitport_amp_share_schedule", "") or ""),
                    "num_preload_transitions": int(args_cli.unitport_amp_preload),
                    "transition_dt": float(args_cli.unitport_amp_transition_dt),
                    "num_amp_obs_history": 1,
                    "amp_obs_terms": list(amp_term_names),
                    "amp_obs_dim": int(amp_data.observation_dim),
                    "dataset_files": [
                        {"path": str(p), "basename": os.path.basename(p)}
                        for p in motion_paths
                    ],
                },
                "loss": {
                    # Documented for provenance. When phase 2 flipped
                    # from LSGAN to BCE we left this so any future
                    # lineage switch has a breadcrumb.
                    "discriminator_loss": "BCEWithLogits",
                    "style_reward_formula": "coef * softplus(logit)",
                },
                # training_motion playback knobs — metadata only, no
                # current runtime branch. Recorded so the deploy stack /
                # post-mortem tooling knows the user's intent even though
                # the data_provider treats all clips uniformly today.
                "motion_playback": {
                    "phase_mode": str(getattr(args_cli, "unitport_amp_phase_mode", "loop")),
                    "random_start_phase": not bool(
                        getattr(args_cli, "unitport_amp_no_random_start_phase", False)
                    ),
                },
            }
            meta_path = write_run_meta(log_dir, run_meta)
            print(
                f"[UnitPort][AMP] Wrote run metadata: {meta_path}",
                flush=True,
            )
        except Exception as exc:
            # Non-fatal: missing unitport_run_meta.yaml degrades the
            # bundle exporter's dispatch but does not break training.
            print(
                f"[UnitPort][AMP] WARNING: failed to write run metadata: {exc}",
                flush=True,
            )
    else:
        # Legacy PPO path — unchanged from before phase_3, except that the
        # wrapper is now ours so a cooperative stop has a step boundary to
        # raise at. The AMP path already had its own wrapper and gets the same
        # check inside it; this subclass exists purely so the PPO path is not
        # the one place a stop cannot reach.
        class _UnitPortStoppableWrapper(_VizStepMixin, RslRlVecEnvWrapper):
            def step(self, actions):  # type: ignore[override]
                _stop_control.raise_if_requested()
                # MRO: this -> _VizStepMixin.step -> RslRlVecEnvWrapper.step, so
                # the stop check still runs BEFORE the simulator and the viz
                # sample still runs AFTER it. Both orders are deliberate.
                return super().step(actions)

        env = _UnitPortStoppableWrapper(env, clip_actions=clip_actions)
        # Advantage normalization (training_pipeline_design.md §4.4 item 3): "grouped" swaps in the PPO subclass
        # that normalizes per Task category; "global" keeps rsl_rl's own PPO untouched.
        _adv_norm = str(_p("advantage_norm", "global"))
        if args_cli.unitport_algorithm == "DISTILL":
            # Training Pipeline path C (§5.4): the stock runner drives the owner-routed learner instead of PPO.
            if _up_cnn_cfg:
                raise ValueError("[il_train_launcher] a CNN LiDAR encoder is not distilled; use an MLP student")
            if _adv_norm != "global":
                raise ValueError("[il_train_launcher] a distillation run has no advantages to normalize per group")
            agent_dict = _unitport_distill_agent(
                agent_dict, env.unwrapped.observation_manager, args_cli.unitport_teachers,
                getattr(sys.modules.get("unitport_env_cfg"), "UNITPORT_DISTILL", None), log_dir)
        elif _adv_norm != "global" or _unitport_lr_groups(args_cli):
            # Learning-rate groups (training_method_panel_design.md §6.2) also need the subclass; else rsl_rl's PPO.
            from application.training.rsl_grouped_ppo import CLASS_NAME as _GROUPED_PPO
            agent_dict["algorithm"]["class_name"] = _GROUPED_PPO
            agent_dict["algorithm"].update(_unitport_lr_groups(args_cli))
            if _adv_norm != "global":
                from application.training import advantage_norm as _AN
                agent_dict["algorithm"]["advantage_norm"] = _AN.check_mode(_adv_norm)
                agent_dict["algorithm"]["advantage_group"] = _AN.launch_group(
                    env.unwrapped.observation_manager, _p("advantage_group_obs", None))
        if _up_cts:
            # The CTS learner subclasses the grouped PPO: learning-rate groups and grouped advantages still apply.
            agent_dict["algorithm"]["class_name"] = _CTS.CLASS_NAME
            agent_dict["algorithm"]["cts"] = _up_cts
            _cts_flat = [g for g in _up_cts["obs_groups"]["actor"] if g not in _up_cts["cnn_cfg"]]
            if len(_cts_flat) != 1:
                raise ValueError(f"[il_train_launcher] the student reads one flat observation group, got {_cts_flat}")
            agent_dict["algorithm"]["cts_head_index"] = _CTS.head_index(
                _CTS.manager_terms(env.unwrapped.observation_manager, _cts_flat[0]))
        runner = OnPolicyRunner(env, agent_dict, log_dir=log_dir, device=device)
        _unitport_scale_actor_output(runner, float(getattr(args_cli, "unitport_actor_init_output_scale", 1.0) or 1.0))
        if _up_cts:
            # LDR-8c: the exporter rebuilds the student and the head from this record (the teacher is never exported).
            _actor = runner.alg.actor
            _cts_record = _CTS.record(_up_cts, obs_dim=_actor.obs_dim, teacher_dim=_actor.teacher_dim,
                                      action_dim=int(env.num_actions), head=_actor.cts_head_index.tolist(),
                                      head_hidden_dims=_actor.hidden_dims, activation=_actor.activation,
                                      normalized=_actor.obs_normalization, images=_actor.images,
                                      teacher_images=_actor.teacher_images)
            os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
            with open(os.path.join(log_dir, "params", _CTS.RUN_RECORD), "w", encoding="utf-8") as _fh:
                json.dump(_cts_record, _fh, indent=2)
        elif _up_cnn_cfg:
            # LDR-7: the exporter rebuilds the CNN actor from this record (agent.yaml never carries cnn_cfg).
            _actor = runner.alg.actor
            _cnn_record = {"schema": "unitport/cnn_actor@1", "obs_groups": agent_dict["obs_groups"],
                           "obs_dim_1d": int(_actor.obs_dim), "activation": agent_dict["actor"].get("activation", "elu"),
                           "images": [{"group": g, "shape": [int(_actor.obs_channels_2d[i]), int(_actor.obs_dims_2d[i][0]),
                                                              int(_actor.obs_dims_2d[i][1])],
                                       "cnn_cfg": agent_dict["actor"]["cnn_cfg"][g]}
                                      for i, g in enumerate(_actor.obs_groups_2d)]}
            os.makedirs(os.path.join(log_dir, "params"), exist_ok=True)
            with open(os.path.join(log_dir, "params", "unitport_cnn.json"), "w", encoding="utf-8") as _fh:
                json.dump(_cnn_record, _fh, indent=2)

    from application.training.policy_checkpoint import install as install_policy_checkpoint
    _policy_modular = hasattr(runner.alg, "save") and hasattr(runner.alg, "load") and hasattr(runner.alg, "actor")
    install_policy_checkpoint(runner, _policy_interface, required=_policy_required, modular=_policy_modular)
    if _policy_required:
        from application.training.policy_checkpoint import validate_environment
        validate_environment(env, _policy_interface)
    from application.training.isaac_lab.training_diagnostics import write_startup_diagnostics
    write_startup_diagnostics(env, log_dir, _joint_names_by_ir_for_perm)
    # LDR-8: the compiled curriculum plan, and (PPO family) the observation-layout stamp every save carries.
    from application.training.isaac_lab import curriculum_runtime as _up_cur
    _up_cur_plan = _up_cur.attach(env.unwrapped)
    if _up_cur_plan is not None:
        print(f"[UnitPort][CURRICULUM] plan: ramps={sorted(_up_cur_plan['ramps'])} "
              f"pinnable={_up_cur_plan['pinnable']}", flush=True)
    if args_cli.unitport_algorithm not in ("AMP_PPO", "DISTILL"):
        from application.training.policy_checkpoint import install_layout_stamp, read_layout_stamp
        _up_cfg_dir = os.path.dirname(os.path.abspath(args_cli.unitport_config)) if args_cli.unitport_config else ""
        if not install_layout_stamp(runner, read_layout_stamp(_up_cfg_dir, log_dir)):
            print("[UnitPort][LAYOUT] WARN: no observation-layout stamp for this compile; "
                  "checkpoints of this run carry none", flush=True)

    # ── Training visualisation ──
    # AFTER the wrapper exists (it is what the sampler hangs on) and after the
    # startup audit (which is what proves the joint names we are about to put on
    # the wire are the live ones). `create` never raises: a picture that cannot
    # start must cost the user nothing, so it prints why and returns None.
    _viz = VizStream.create(
        env,
        enabled=bool(getattr(args_cli, "unitport_viz", False)),
        robot_sku=str(getattr(args_cli, "unitport_robot_sku", "") or ""),
        engine=engine_label(env),
        hz=float(getattr(args_cli, "unitport_viz_hz", 10.0) or 10.0),
        env_index=int(getattr(args_cli, "unitport_viz_env", 0) or 0),
        log_dir=log_dir,
        clip_interval=int(getattr(args_cli, "unitport_viz_clip_interval", 0) or 0),
        clip_length=int(getattr(args_cli, "unitport_viz_clip_length", 0) or 0),
        num_steps_per_env=int(getattr(agent_cfg, "num_steps_per_env", 24) or 24),
        config_dir=os.path.dirname(os.path.abspath(args_cli.unitport_config)) if args_cli.unitport_config else "",
    )
    env.unitport_viz = _viz

    # Dump configs
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)

    # ── Resume from Start Point (optional) ──
    # UnitPort's BaseAssetNode feeds an absolute checkpoint path down the
    # graph; the backend forwards it as --load_run (always) plus an optional
    # --checkpoint filename. RSL-RL's OnPolicyRunner.load() expects a full
    # .pt path, so we reassemble it here.
    resume_path = ""
    if args_cli.load_run:
        lr = Path(args_cli.load_run)
        if args_cli.checkpoint:
            resume_path = str(lr / args_cli.checkpoint)
        elif lr.is_file():
            resume_path = str(lr)
        else:
            # Directory with no explicit filename — pick the newest model_*.pt
            candidates = sorted(lr.glob("model_*.pt"))
            if candidates:
                resume_path = str(candidates[-1])
    if resume_path and os.path.isfile(resume_path):
        warm = bool(getattr(args_cli, "unitport_warm_start_actor", False))
        mode_label = "warm-start (actor only)" if warm else "full resume"
        # A DEPLOYMENT artifact (exported policy.onnx / TorchScript) is NOT a
        # training checkpoint: it carries only the traced actor graph — no
        # critic / optimizer / state_dict to seed training, and torch.load on
        # an ONNX file would otherwise abort with a cryptic unpickling error.
        # Fail loud with the actionable fix (CLAUDE.md §8).
        if resume_path.lower().endswith((".onnx", ".ts")):
            print(
                f"[UnitPort] ERROR: the selected Start Point {resume_path!r} is "
                f"an exported DEPLOYMENT artifact (ONNX/TorchScript), not a "
                f"training checkpoint. Warm-start / resume needs the previous "
                f"run's PyTorch checkpoint — a model_*.pt under "
                f"training/runs/isaac_lab/<run_id>/ (e.g. the latest "
                f"model_<N>.pt). Re-pick the Start Point as that run (or its "
                f"model_*.pt), or choose 'New'. Aborting.",
                flush=True,
            )
            sys.exit(5)
        print(
            f"[UnitPort] Loading checkpoint ({mode_label}): {resume_path}",
            flush=True,
        )
        try:
            # AmpOnPolicyRunner.load() accepts the kwarg; RSL-RL's stock
            # OnPolicyRunner.load() does not. Fall back to a manual
            # actor-only load for the non-AMP path.
            _is_amp_run = args_cli.unitport_algorithm == "AMP_PPO"
            if args_cli.unitport_algorithm == "DISTILL" and not _policy_required:
                # A student resumes its own save; any rsl_rl actor save warm-starts it (routed_distillation.load).
                runner.load(resume_path, load_cfg={"actor": True} if warm else None)
                if warm:
                    runner.current_learning_iteration = 0
            elif _policy_required and not _is_amp_run:
                if not _policy_modular:
                    raise ValueError("policy_runner_checkpoint_layout_unsupported")
                from application.training.policy_checkpoint import load_modular_checkpoint
                load_modular_checkpoint(runner, resume_path, warm=warm)
            elif warm and not _is_amp_run:
                # resume_path is user-selected via the GUI's checkpoint picker
                # → untrusted-possible pickle. Funnel through the SHA-256 /
                # consent gate. Plan P1-1.
                from application.training._ckpt_safety import load_checkpoint_safely
                loaded = load_checkpoint_safely(resume_path)
                if not _up_cts and any(str(k).startswith("cts_head.") for k in (loaded.get("actor_state_dict") or {})):
                    raise ValueError("a teacher-student checkpoint warm-starts only a teacher-student run")
                # rsl-rl 5.x: the actor alone, by the algorithm's own loader (alg.actor_critic is gone).
                runner.alg.load(loaded, {"actor": True}, False)
                runner.current_learning_iteration = 0
            elif warm:
                runner.load(resume_path, warm_start_actor=True)
            else:
                runner.load(resume_path)
        except Exception as exc:
            print(
                f"[UnitPort] ERROR: runner.load() failed ({exc}). "
                f"Aborting — refusing to silently discard the user-selected "
                f"Start Point. Fix the canvas architecture to match the "
                f"checkpoint or pick 'New' in Start Point.",
                flush=True,
            )
            sys.exit(5)
    elif args_cli.load_run:
        print(f"[UnitPort] WARNING: --load_run={args_cli.load_run!r} did not "
              f"resolve to a readable checkpoint; starting from scratch",
              flush=True)
    # A resume continues every curriculum ramp from the loaded iteration; a warm start (iteration 0) restarts them.
    _up_cur.set_start_iteration(env.unwrapped, int(getattr(runner, "current_learning_iteration", 0) or 0))
    if _up_cts:
        # LDR-8c: the student's share and weight ramp from the same iteration (a warm start restarts the ramp).
        runner.alg.cts_set_iteration(int(getattr(runner, "current_learning_iteration", 0) or 0))

    # ── PPO exploration (new_task_design.md §R.11) ──
    # After any checkpoint load, so a resumed run gets the canvas's noise rather
    # than the one it was saved with.
    if args_cli.unitport_algorithm not in ("AMP_PPO", "DISTILL"):
        _std_mode = str(getattr(args_cli, "unitport_action_std_mode", "learned"))
        _unitport_apply_action_std(runner, _std_mode,
                                   _init_std(1.0) if _std_mode == "fixed"
                                   else float(getattr(args_cli, "unitport_action_std", 0.0) or 0.0),
                                   float(getattr(args_cli, "unitport_action_std_min", 0.0) or 0.0))

    # Train
    # AMP_PPO path: stage_schedule (when present) was injected into
    # amp_runner_cfg["stage_schedule"] above and the vendored
    # AMPOnPolicyRunner dispatches stages internally. The PPO path uses
    # stock rsl_rl OnPolicyRunner which has no stage awareness, so we
    # decode the schedule here and drive stages with an explicit loop
    # that mutates runner.alg between learn() calls.
    _ppo_stages = []
    if args_cli.unitport_algorithm == "DISTILL" and getattr(args_cli, "unitport_stage_schedule", ""):
        raise ValueError("[il_train_launcher] a distillation run has no training stages")
    if args_cli.unitport_algorithm != "AMP_PPO" and getattr(
        args_cli, "unitport_stage_schedule", ""
    ):
        import base64 as _b64
        try:
            _decoded = _b64.b64decode(
                args_cli.unitport_stage_schedule
            ).decode("utf-8")
            _ppo_sched = json.loads(_decoded)
            if isinstance(_ppo_sched, list):
                _ppo_stages = _ppo_sched
            elif isinstance(_ppo_sched, dict):
                _ppo_stages = _ppo_sched.get("stages") or []
        except Exception as _e:
            print(
                f"[UnitPort][STAGE/PPO] decode failed: {_e}; "
                f"falling back to single-stage training.",
                flush=True,
            )

    if _ppo_stages:
        print(
            f"[UnitPort][STAGE/PPO] {len(_ppo_stages)} stage(s) detected; "
            f"running explicit stage loop.",
            flush=True,
        )
        for _i, _stage in enumerate(_ppo_stages):
            if not isinstance(_stage, dict):
                continue
            # CLAUDE.md §1.8: distinguish "iterations field missing" (config
            # bug, raise) from "iterations explicitly 0" (intentional disable
            # sentinel, skip with WARN). The previous chained `get(..., 0)
            # or 0` collapsed both into "skip silently", masking
            # curriculum_schedule_json wiring bugs that produced 0-iter
            # stages by accident.
            if "iterations" not in _stage:
                raise ValueError(
                    f"[UnitPort][STAGE/PPO] stage[{_i}] is missing the "
                    f"'iterations' field — refusing to skip silently. Fix "
                    f"the curriculum_schedule_json on the canvas."
                )
            try:
                _iters = int(_stage["iterations"])
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"[UnitPort][STAGE/PPO] stage[{_i}].iterations="
                    f"{_stage['iterations']!r} is not an integer."
                ) from exc
            if _iters < 0:
                raise ValueError(
                    f"[UnitPort][STAGE/PPO] stage[{_i}].iterations={_iters} "
                    f"is negative — invalid."
                )
            if _iters == 0:
                print(
                    f"[UnitPort][STAGE/PPO] stage[{_i}] iterations=0 "
                    f"(explicit disable sentinel), skipped",
                    flush=True,
                )
                continue
            _tp = _stage.get("train_pipe", {}) if isinstance(_stage, dict) else {}
            _up_pins = _up_cur.pin_stage(env.unwrapped, _tp if isinstance(_tp, dict) else {},
                                         stage=f"stage[{_i}]")
            if _up_pins:
                print(f"[UnitPort][STAGE/PPO] stage[{_i}] curriculum pins {_up_pins}", flush=True)
            # Apply PPO overrides on runner.alg (rsl_rl PPO class). Only
            # the handful of fields that have a direct mutable counterpart
            # are touched here; anything else (num_minibatches, schedule)
            # is structurally baked at runner construction and ignored.
            if isinstance(_tp, dict):
                if "learning_rate" in _tp:
                    try:
                        new_lr = float(_tp["learning_rate"])
                        for _pg in runner.alg.optimizer.param_groups:
                            _pg["lr"] = new_lr
                        if hasattr(runner.alg, "learning_rate"):
                            runner.alg.learning_rate = new_lr
                        print(
                            f"[UnitPort][STAGE/PPO] stage[{_i}] learning_rate -> {new_lr}",
                            flush=True,
                        )
                    except (TypeError, ValueError):
                        pass
                if "entropy_coef" in _tp and hasattr(runner.alg, "entropy_coef"):
                    try:
                        runner.alg.entropy_coef = float(_tp["entropy_coef"])
                        print(
                            f"[UnitPort][STAGE/PPO] stage[{_i}] entropy_coef -> "
                            f"{runner.alg.entropy_coef}",
                            flush=True,
                        )
                    except (TypeError, ValueError):
                        pass
                if "clip_param" in _tp and hasattr(runner.alg, "clip_param"):
                    try:
                        runner.alg.clip_param = float(_tp["clip_param"])
                        print(
                            f"[UnitPort][STAGE/PPO] stage[{_i}] clip_param -> "
                            f"{runner.alg.clip_param}",
                            flush=True,
                        )
                    except (TypeError, ValueError):
                        pass
            print(
                f"[UnitPort][STAGE/PPO] stage[{_i}] training {_iters} iter(s)",
                flush=True,
            )
            _unitport_learn(
                runner,
                log_dir,
                num_learning_iterations=_iters,
                init_at_random_ep_len=(_i == 0),
            )
    else:
        _unitport_learn(
            runner,
            log_dir,
            num_learning_iterations=agent_cfg.max_iterations,
            init_at_random_ep_len=True,
        )
    _nonfinite_guard.finish()

    # ── Capture the live articulation joint order (sim2sim joint-order fix) ──
    # The exported ONNX emits its action vector in the LIVE PhysX articulation
    # order (JointPositionAction's ".*" resolves to it). bundle_finalizer orders
    # the deploy bundle's per-joint arrays by this captured order — never by a
    # separately-dumped USD prim order, which can disagree and scramble joints.
    # Best-effort: a capture failure must never fail an already-completed run.
    try:
        from application.training.isaac_lab.joint_order_capture import (
            capture_and_write,
        )
        _jo = capture_and_write(env, log_dir)
        if _jo is not None:
            print(
                f"[UnitPort][JOINTORDER] captured live articulation order "
                f"(source={_jo.get('source')}, "
                f"{len(_jo.get('joint_names') or [])} joints) "
                f"→ articulation_joint_order.json",
                flush=True,
            )
    except Exception as _jo_exc:  # noqa: BLE001
        print(
            f"[UnitPort][JOINTORDER] WARN: could not capture live articulation "
            f"joint order: {_jo_exc} — bundle finalize will fall back to the "
            f"registry USD order (UNVERIFIED; may be mis-ordered).",
            flush=True,
        )

    # ── Sentinel: training loop completed ──
    # Two reasons this is critical:
    #
    # 1. RSL-RL prints "Learning iteration {it}/{max}" with ``it`` running
    #    0..max-1, so the LAST iteration line is e.g. "1499/1500" — the
    #    progress bar would otherwise sit at 99% forever even though
    #    training is fully done. The backend normalises the displayed
    #    progress to 100% the moment it sees this sentinel.
    #
    # 2. Isaac Sim's ``simulation_app.close()`` (and sometimes
    #    ``env.close()``) can hang for minutes — or indefinitely — at
    #    shutdown on Windows because Kit holds onto extension threads /
    #    asset workers. The backend's stdout-tail loop blocks on
    #    ``for line in process.stdout`` until the process actually exits,
    #    so a hung shutdown leaves the UI stuck at 99% with no error.
    #
    # The fix is to (a) print the sentinel + flush so the backend can mark
    # training as 100% done immediately, and (b) force-exit the process
    # with ``os._exit(0)`` so the OS reaps any hung Kit / Omniverse
    # threads and the parent's stdout pipe closes promptly. We still try
    # ``env.close()`` first, with a hard timeout via ``threading.Timer``,
    # so any clean MuJoCo / RSL-RL teardown finishes when it can.
    print(f"Training time: {round(time.time() - start_time, 2)} seconds", flush=True)
    # Evaluation runs at the curriculum's final difficulty: no stage pin, every ramp at its end.
    _up_cur.finish(env.unwrapped)

    # ── Post-training eval (eval_config canvas node) ──
    # Runs N deterministic episodes on the *training* env (we do not tear
    # down + rebuild — Isaac Sim shutdown is the canonical hang source on
    # Windows, and the existing 4096-env training scene is more than
    # adequate to collect a representative sample). Writes eval_results.json
    # next to the run dir so the bundle finalizer can include it. Skipped
    # entirely when eval_episodes==0 (the canvas had no eval_config node).
    if args_cli.unitport_eval_plan:
        from application.training.isaac_lab.evaluator import parse_eval_plan, run_evaluation
        _eval_plan = parse_eval_plan(args_cli.unitport_eval_plan)
        _eval_checkpoints = [path for path in Path(log_dir).glob("model_*.pt")
                             if path.stem.rsplit("_", 1)[-1].isdigit()]
        if not _eval_checkpoints:
            raise RuntimeError("Evaluation requires a real saved training checkpoint")
        _eval_iteration = max(int(path.stem.rsplit("_", 1)[-1]) for path in _eval_checkpoints)
        run_evaluation(runner, _eval_plan, log_dir, checkpoint_iteration=_eval_iteration)

    _eval_target = int(getattr(args_cli, "unitport_eval_episodes", 0) or 0)
    if _eval_target > 0 and not args_cli.unitport_eval_plan:
        print(
            f"[UnitPort][EVAL] starting: target={_eval_target} episodes "
            f"deterministic={not args_cli.unitport_eval_stochastic}",
            flush=True,
        )
        # Sentinel — runner shape mismatch (newer rsl_rl, SB3 wrappers,
        # custom AMP runner without an ``.alg.actor_critic`` attr) should
        # silently skip eval instead of surfacing as a "(non-fatal) failed"
        # noise line. Training output (checkpoints + save_best_model) is
        # unaffected, so this is genuinely a routing decision, not a fault.
        class _EvalSkipped(RuntimeError):
            pass

        try:
            from application.training.policy_checkpoint import evaluation_policy
            _eval_policy, _norm_obs = evaluation_policy(
                runner, device=device, stochastic=bool(args_cli.unitport_eval_stochastic))
            # THE SAME COERCION THE RUNNER USES, never a second guess at it.
            # `get_observations()` has returned a bare tensor, a
            # `(tensor, extras)` pair, a dict and a TensorDict across Isaac Lab
            # releases. Unpacking it as a 2-tuple here iterated the tensor's
            # ROWS, so it failed with "too many values to unpack (expected 2)"
            # on every run with more than two environments -- which is every
            # run -- and the eval has therefore never once produced a result.

            _obs = _norm_obs(env.get_observations())
            _n_envs = int(env.num_envs)
            _ep_reward = torch.zeros(_n_envs, device=device)
            _ep_length = torch.zeros(_n_envs, device=device, dtype=torch.long)
            _completed_rewards = []
            _completed_lengths = []
            _max_eval_steps = max(500, _eval_target * 50 // max(1, _n_envs) + 200)
            # INFERENCE MODE, THE MODE THE ROLLOUTS RAN IN -- never no_grad.
            # This env was stepped for the whole run inside rsl_rl's
            # `torch.inference_mode()`, so every buffer a term REBOUND there is
            # an inference tensor (the gait command's `_phase_clock = (...) % 1`
            # is one). Under no_grad the first reset's in-place
            # `_phase_clock[env_ids] = 0.0` raised "Inplace update to inference
            # tensor outside InferenceMode" and no eval ever finished (AI Build
            # report 2026-11-04). The plan evaluator uses the same mode.
            with torch.inference_mode():
                for _step in range(_max_eval_steps):
                    _actions = _eval_policy(_obs)
                    _stepped = env.step(_actions)
                    # ARITY READ, NOT ASSUMED: this block runs on BOTH paths.
                    # The AMP wrapper normalises to 4, the stock Isaac Lab one
                    # can hand back 5 (obs, rew, terminated, truncated, infos).
                    if isinstance(_stepped, tuple) and len(_stepped) == 5:
                        _obs, _rew, _term, _trunc, _info = _stepped
                        _dones = _term | _trunc
                    else:
                        _obs, _rew, _dones, _info = _stepped
                    _obs = _norm_obs(_obs)
                    # (N, 1) -> (N). Isaac Lab hands rewards and dones back
                    # with a trailing singleton on some releases, and
                    # `_ep_reward` is (N,): adding a (N, 1) to it BROADCASTS to
                    # (N, N) and every number after that is nonsense with no
                    # error anywhere. This whole loop is unexercised -- the eval
                    # has never reached it -- so the first run that gets here
                    # must not be the one that discovers this. Squeezed only
                    # when the trailing dim is exactly 1, which is unambiguous.
                    if getattr(_rew, "ndim", 1) > 1 and _rew.shape[-1] == 1:
                        _rew = _rew.squeeze(-1)
                    if getattr(_dones, "ndim", 1) > 1 and _dones.shape[-1] == 1:
                        _dones = _dones.squeeze(-1)
                    _ep_reward = _ep_reward + _rew
                    _ep_length = _ep_length + 1
                    if _dones.any():
                        _done_idx = _dones.nonzero(as_tuple=False).squeeze(-1)
                        for _i in _done_idx.tolist():
                            _completed_rewards.append(float(_ep_reward[_i].item()))
                            _completed_lengths.append(int(_ep_length[_i].item()))
                        _ep_reward[_done_idx] = 0.0
                        _ep_length[_done_idx] = 0
                        if len(_completed_rewards) >= _eval_target:
                            break
            _completed_rewards = _completed_rewards[:_eval_target]
            _completed_lengths = _completed_lengths[:_eval_target]
            if _completed_rewards:
                _mean_r = sum(_completed_rewards) / len(_completed_rewards)
                _mean_l = sum(_completed_lengths) / len(_completed_lengths)
                _max_r = max(_completed_rewards)
                _min_r = min(_completed_rewards)
                _success_thresh = float(args_cli.unitport_eval_success_threshold) * (_max_r if _max_r > 0 else 1.0)
                _success_rate = sum(1 for _r in _completed_rewards if _r >= _success_thresh) / len(_completed_rewards)
                _eval_results = {
                    "eval_episodes": len(_completed_rewards),
                    "mean_reward": _mean_r,
                    "max_reward": _max_r,
                    "min_reward": _min_r,
                    "mean_episode_length": _mean_l,
                    "success_threshold_ratio": float(args_cli.unitport_eval_success_threshold),
                    "success_rate": _success_rate,
                    "deterministic": not bool(args_cli.unitport_eval_stochastic),
                    "video_dir": str(getattr(args_cli, "unitport_eval_video_dir", "") or ""),
                }
                _eval_path = os.path.join(log_dir, "eval_results.json")
                with open(_eval_path, "w", encoding="utf-8") as _fh:
                    json.dump(_eval_results, _fh, indent=2)
                from application.training.isaac_lab.training_diagnostics import report_evaluation_file
                report_evaluation_file(_eval_path)
                print(
                    f"[UnitPort][EVAL] done: mean_reward={_mean_r:.3f} "
                    f"mean_ep_len={_mean_l:.1f} success_rate={_success_rate:.2f} "
                    f"→ {_eval_path}",
                    flush=True,
                )
            else:
                print(
                    "[UnitPort][EVAL] no episodes completed within "
                    f"{_max_eval_steps} steps; eval_results.json not written.",
                    flush=True,
                )
        except _EvalSkipped as _skip_exc:
            print(
                f"[UnitPort][EVAL] skipped: {_skip_exc}; training output "
                f"is still valid.",
                flush=True,
            )
        except Exception as _eval_exc:
            # WITH THE TYPE AND THE LINE. What shipped here was
            # "too many values to unpack (expected 2)" -- true, and
            # attributable to nothing: this block reads the env three different
            # ways and the sentence named none of them. `eval_results.json` is
            # read by no consumer in this repo, so the failure really is
            # non-fatal, and that is exactly why it has to be legible: nothing
            # downstream will ever fail loudly enough to send someone looking.
            import traceback as _tb  # noqa: PLC0415
            _what = "".join(
                _tb.format_exception_only(type(_eval_exc), _eval_exc)).strip()
            _fr = _tb.extract_tb(_eval_exc.__traceback__)
            _at = (f" at {os.path.basename(_fr[-1].filename)}:{_fr[-1].lineno}"
                   if _fr else "")
            print(f"[UnitPort][EVAL] failed (non-fatal): {_what}{_at}. The "
                  f"checkpoints and the exported bundle are unaffected -- "
                  f"the post-training evaluation summary is unavailable.", flush=True)

    # ── save_best_model: post-hoc best-checkpoint snapshot ──
    # rsl_rl's OnPolicyRunner has no per-iter best-tracking callback API,
    # so the closest we can do post-hoc is identify the highest-iter
    # checkpoint (under save_interval cadence, training reward is usually
    # monotonic enough that the last checkpoint is also the best). Copy
    # it to model_best.pt so the bundle exporter / play launcher can
    # reference it by name regardless of how many model_<N>.pt files
    # accumulated. When save_best_model is False, do nothing.
    if getattr(args_cli, "unitport_save_best_model", False):
        try:
            import shutil
            _ckpt_dir = Path(log_dir)
            _candidates = sorted(
                _ckpt_dir.glob("model_*.pt"),
                key=lambda p: int(p.stem.rsplit("_", 1)[-1]) if p.stem.rsplit("_", 1)[-1].isdigit() else -1,
                reverse=True,
            )
            if _candidates:
                _best = _candidates[0]
                _best_dst = _ckpt_dir / "model_best.pt"
                shutil.copy2(str(_best), str(_best_dst))
                print(
                    f"[UnitPort][EVAL] save_best_model: {_best.name} → "
                    f"model_best.pt (post-hoc; last-checkpoint heuristic)",
                    flush=True,
                )
            else:
                print(
                    "[UnitPort][EVAL] save_best_model: no model_*.pt found; "
                    "nothing to snapshot.",
                    flush=True,
                )
        except Exception as _exc:
            print(f"[UnitPort][EVAL] save_best_model failed: {_exc}", flush=True)

    print("[UnitPort] TRAINING_LOOP_DONE", flush=True)

    import threading

    def _force_exit_after(deadline_s: float) -> None:
        # Watchdog: if env.close() / sim_app.close() is still running
        # after `deadline_s`, abandon graceful shutdown and exit.
        timer = threading.Timer(deadline_s, lambda: os._exit(0))
        timer.daemon = True
        timer.start()
        return timer

    _watchdog = _force_exit_after(15.0)
    try:
        env.close()
    except Exception as exc:
        print(f"[UnitPort] env.close() failed (ignored): {exc}", flush=True)
    print("[UnitPort] ENV_CLOSED", flush=True)
    _watchdog.cancel()

    # Skip simulation_app.close() entirely on the way out — it's the
    # canonical hang source on Windows. os._exit bypasses Python atexit
    # handlers AND any non-daemon threads still spinning inside Kit, so
    # the subprocess closes its stdout immediately and the parent backend
    # can transition to MSG_FINISHED.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def _unitport_learn(runner, log_dir, *, num_learning_iterations, init_at_random_ep_len):
    """runner.learn(), plus the cooperative-stop path (web ruling D2 tier 1).

    On a stop request the trainer saves at the iteration it is ON — not at the
    last save_interval boundary, which with the default of 100 means a run
    stopped at iteration 40 would otherwise lose all 40.

    RETURNS NORMALLY on a stop. That is the important part: everything after
    the learn() call in this file — the live joint-order capture, the
    model_best snapshot, TRAINING_LOOP_DONE — is what makes a checkpoint
    EXPORTABLE. A stopped run that saved a .pt and exited would look finished
    and produce a bundle whose per-joint arrays are ordered by something other
    than the live PhysX articulation, i.e. scrambled joints in sim2sim.
    """
    _stop_control.start_watcher()   # idempotent; a no-op when nothing is watching
    viz = getattr(getattr(runner, "env", None), "unitport_viz", None)
    try:
        runner.learn(
            num_learning_iterations=num_learning_iterations,
            init_at_random_ep_len=init_at_random_ep_len,
        )
        if viz is not None:
            viz.close("run_ended")
    except _stop_control.UnitPortStopRequested as stop:
        if viz is not None:
            # SAY THAT IT ENDED. A viewer whose stream simply stops cannot tell
            # "the run was stopped" from "my connection broke", and those two
            # want opposite things from the user.
            viz.close("stopped", str(stop.reason))
        it = getattr(runner, "current_learning_iteration", None)
        import os as _os

        # RSL-RL's OWN NAME, model_<iteration>.pt, because every reader parses
        # exactly that: the agent's and the helper's checkpoint scans
        # (`model_(\d+)\.pt$`) and the finalizer's `_iter_num`. The earlier
        # `model_stop_<it>.pt` matched none of them, so the stop-point save was
        # invisible -- Stop & save waited out its window, exported the last
        # periodic checkpoint and deleted the stop one with the workspace.
        # Same iteration as a periodic save means the same weights (they only
        # change at the end of an iteration), so overwriting it loses nothing.
        name = f"model_{it}.pt" if it is not None else "model_stop.pt"
        # RSL-RL writes its own checkpoints into a timestamped sub-directory of
        # log_dir; ours goes to the same place its save() would put it, so the
        # agent's "newest model_*.pt" scan and the export both find it exactly
        # the way they find a periodic one.
        target = _os.path.join(getattr(runner, "log_dir", None) or log_dir, name)
        try:
            runner.save(target)
            print(f"[UnitPort][STOP] saved {name} at iteration {it} ({stop.reason})", flush=True)
        except Exception as exc:  # noqa: BLE001
            # Report and continue: the last periodic checkpoint is still there,
            # and the agent reports which KIND it ended up with. Re-raising here
            # would skip the finalization below and turn a partial success into
            # a total loss.
            print(f"[UnitPort][STOP] could not save at the stop point: {exc}", flush=True)


# EVERYTHING THIS MODULE DEFINES MUST BE ABOVE THE ENTRY BLOCK BELOW.
#
# `isaaclab.sh -p <this file>` runs it as __main__, so `main()` is called
# while the module body is still executing — a def placed after that call
# has not run yet and the name does not exist. `_unitport_learn` was
# appended to the end of the file and died as `NameError: name
# '_unitport_learn' is not defined` after a full Isaac boot, in main(), on a
# paid GPU (2026-08-26). It never failed in the desktop app either — it had
# simply never run there.
#
# _dev_tools/build_remote_payload.py and _local_helper/tests/test_payload.py
# both refuse a payload whose launcher defines anything after this block.
if __name__ == "__main__":
    # A RUN THAT RAISED MUST EXIT NON-ZERO. An exception out of main() used to
    # unwind into Kit's own shutdown, which ends the interpreter with status 0:
    # a policy that went NaN at iteration 34 printed its traceback and was then
    # reported `completed` (2026-09-28, run-1790591583908-571e727a21). Every
    # caller decides success from the exit status, so the traceback is printed
    # here and the process leaves with 1 before Kit can overwrite it -- the same
    # move the env-cfg load above already makes for its own failure.
    try:
        main()
    except SystemExit as _exit:
        sys.stdout.flush()
        sys.stderr.flush()
        _code = _exit.code
        os._exit(_code if isinstance(_code, int) else (0 if _code is None else 1))
    except BaseException:  # noqa: BLE001 - every escape must say it failed
        import traceback as _main_traceback

        _main_traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(1)
    # Unreachable in normal flow because main() ends with os._exit(0).
    # Kept for safety in case main() short-circuits before training.
    simulation_app.close()
