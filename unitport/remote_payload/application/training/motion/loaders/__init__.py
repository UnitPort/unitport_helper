# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0

"""Motion loaders — ``format_id → ReferenceMotionContract``.

Three formats are supported out of the box:

- ``unitport_npy`` — legacy ``.npy`` rows of joint positions; produces a
  tracking-only :class:`MotionClip` with no AMP payload.
- ``amp_legged_gym`` — DeepMimic-style 61-float JSON/txt (root pose +
  joints + toes + velocities). Produces an AMP-capable clip and reorders
  legs FR/FL/RR/RL → FL/FR/RL/RR to match UnitPort's canonical ordering.
- ``loco_mujoco_unitree_h1`` — loco-mujoco trajectory ``.npz`` recorded
  against the 19-DoF Unitree H1 (``h1.xml``) environment. Adapter is
  dependency-free (no ``jax`` / ``flax`` imports) — see ``loco_mujoco.py``
  for the upstream key-layout pin.
- ``lafan_unitree_g1`` — LAFAN1 Unitree-G1 retargeting ``.csv`` (36 cols:
  root pose + 29 joint angles, 30 FPS, pose-only). Produces an AMP-capable
  clip; joint/root velocities are derived by finite differencing (body
  frame). See ``lafan_g1.py``.
- ``unitport_motion`` — a MotionPackage ``unitport.motion/v1`` (directory,
  ``manifest.json`` or ``motion.npz``); columns are the robot's own joints,
  routed by name. See ``motion/package.py`` and ``unitport_motion.py``.
- ``mujoco_qpos_npz`` — a qpos-style ``.npz`` (free-root ``qpos``,
  ``joint_names``, ``fps``), read without pickle. See ``unitport_motion.py``.

Loaders return a :class:`ReferenceMotionContract` that wraps the
:class:`MotionClip` payload with the metadata required to route it to
the right consumer (``consumption_mode``) and to record where it came
from (``source_info``). Callers that only need the numeric payload
extract it via ``contract.clip``.

Registration is explicit
------------------------
Built-in loaders register at package-import time via the two
:func:`register_loader` calls below — never via class side-effects
(``__init_subclass__`` hooks, decorators). This keeps "which loaders
are built-in" greppable in a single place: ``grep "register_loader("
src/application/training/motion/loaders/__init__.py`` lists the set.

External plugins call :func:`register_loader` after importing this
subpackage; :func:`get_loader` is the unified factory entry point.
"""
from __future__ import annotations

from application.training.motion.loaders.amp_legged_gym import AMPLegGymLoader
from application.training.motion.loaders.augment import mirror_motion_clip
from application.training.motion.loaders.base import (
    LOADER_REGISTRY,
    LoaderError,
    MotionLoader,
    get_loader,
    list_loader_formats,
    register_loader,
)
from application.training.motion.loaders.lafan_g1 import LAFANUnitreeG1Loader
from application.training.motion.loaders.loco_mujoco import (
    LocoMujocoUnitreeH1Loader,
)
from application.training.motion.loaders.npy import NpyLoader
from application.training.motion.loaders.unitport_motion import (
    MotionPackageLoader,
    QposNpzLoader,
)


# Explicit factory registration — see the module docstring for why this
# is preferred over class-side-effect (decorator / __init_subclass__).
register_loader(NpyLoader)
register_loader(AMPLegGymLoader)
register_loader(LocoMujocoUnitreeH1Loader)
register_loader(LAFANUnitreeG1Loader)
register_loader(MotionPackageLoader)
register_loader(QposNpzLoader)


# ---------------------------------------------------------------------------
# Format detection (file extension → format_id)
# ---------------------------------------------------------------------------

#: Map each motion file extension to its single registered loader. The
#: amp pipeline reads the format from the bytes (the file extension is
#: the discriminator today — each supported extension has exactly one
#: loader) rather than carrying a redundant ``motion_format`` schema
#: field across the canvas → spec → CLI chain. A new format that shares
#: an extension with an existing one (e.g. an H1 ``.csv``) would make
#: this 1:1 map ambiguous — at that point add a content probe here, not
#: a positional assumption. ``.npz`` is that case: ``_probe_content``
#: claims a local package / qpos npz first, and this map stays the
#: fallback (and the set the page's ``MOTION_IR`` catalog mirrors). Loaders still fail loud on a column/shape
#: mismatch, so a wrong-skeleton file under the right extension cannot
#: load silently.
_EXT_TO_FORMAT = {
    ".csv": "lafan_unitree_g1",
    ".npz": "loco_mujoco_unitree_h1",
    ".npy": "unitport_npy",
    ".txt": "amp_legged_gym",
    ".json": "amp_legged_gym",
}


#: Extensions more than one registered format writes; only the content tells them apart.
_SHARED_EXTENSIONS = frozenset({".npz"})


def _probe_content(p) -> str:
    """The format a local file's CONTENT names, or "" to fall back to its extension.

    ``.npz`` is shared by three formats, so its loader is chosen from the
    archive's array names (read without loading any array or pickle):

    * ``root_pos`` + ``root_quat`` + ``joint_pos`` → ``unitport_motion``;
    * ``qpos`` + ``joint_names`` + ``fps`` → ``mujoco_qpos_npz``;
    * anything else → "" (the extension's ``loco_mujoco_unitree_h1``).

    Each claimed key set holds a key the pinned loco-mujoco schema does not
    (``root_pos``, ``fps``), and the H1 loader refuses any key outside that
    schema, so every ``.npz`` the H1 loader ever accepted still reaches it.

    A package directory, or a ``manifest.json`` declaring
    ``unitport.motion/v1``, is ``unitport_motion``. A path that is not a local
    file (a storage URI) falls back to the extension, as before.
    """
    from application.training.motion import package as _pkg

    try:
        if p.is_dir():
            return MotionPackageLoader.format_id if (p / _pkg.MANIFEST).is_file() else ""
        if not p.is_file():
            return ""
    except OSError:
        return ""
    ext = p.suffix.lower()
    if ext == ".json":
        return MotionPackageLoader.format_id if _pkg.is_package_manifest(p) else ""
    if ext != ".npz":
        return ""
    keys = _pkg.npz_keys(p)
    if keys is None:
        return ""
    if _pkg.is_package_npz_keys(keys):
        return MotionPackageLoader.format_id
    if _pkg.is_qpos_npz_keys(keys):
        return QposNpzLoader.format_id
    return ""


def format_needs_bytes(path) -> bool:
    """True when ``path`` is not a local file and its extension is shared by several formats (``.npz``).

    Such a reference (a ``storage://`` URI of a package's ``motion.npz``, a qpos ``.npz`` or a loco-mujoco
    trajectory) cannot be classified until its bytes are read, so a caller that holds only the reference must not
    act on :func:`detect_motion_format`'s extension fallback; the compile classifies it once the clip is staged.
    """
    from pathlib import Path as _Path

    p = _Path(path)
    try:
        if p.exists():
            return False
    except (OSError, ValueError):
        pass
    return p.suffix.lower() in _SHARED_EXTENSIONS


def detect_motion_format(path) -> str:
    """Resolve the registered ``format_id`` for a motion file: content first, then extension.

    A local ``.npz`` / ``manifest.json`` / package directory is classified by
    :func:`_probe_content`; everything else (and anything the probe does not
    claim) by extension. Raises :class:`LoaderError` on an unknown extension
    — there is no silent default (CLAUDE.md §8). Used by the AMP data
    provider so a canvas can mix robot families (Go2 ``.txt`` vs G1
    ``.csv``) without a per-node format field: the loader is selected from
    the file the user picked, and its own shape check rejects a mismatched
    skeleton.
    """
    from pathlib import Path as _Path

    probed = _probe_content(_Path(path))
    if probed:
        return probed
    ext = _Path(path).suffix.lower()
    fid = _EXT_TO_FORMAT.get(ext)
    if not fid:
        raise LoaderError(
            f"detect_motion_format: cannot resolve a motion loader for "
            f"{path!r} (extension {ext!r}). Known extensions: "
            f"{sorted(_EXT_TO_FORMAT)}. Add the extension → format_id "
            f"mapping to motion/loaders/__init__._EXT_TO_FORMAT and "
            f"register the matching loader."
        )
    return fid


__all__ = [
    "MotionLoader",
    "LoaderError",
    "LOADER_REGISTRY",
    "register_loader",
    "list_loader_formats",
    "get_loader",
    "NpyLoader",
    "AMPLegGymLoader",
    "LocoMujocoUnitreeH1Loader",
    "LAFANUnitreeG1Loader",
    "MotionPackageLoader",
    "QposNpzLoader",
    "mirror_motion_clip",
    "detect_motion_format",
    "format_needs_bytes",
]
