# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0

"""``unitport_motion`` and ``mujoco_qpos_npz`` — joint-name–routed clip loaders.

* ``unitport_motion`` reads a MotionPackage (``motion/package.py``): the
  package directory, its ``manifest.json`` or its ``motion.npz``.
* ``mujoco_qpos_npz`` reads a qpos-style ``.npz`` (``qpos`` (F, 7+N) with a
  free root, ``joint_names``, ``fps``) directly, through the same reader the
  package importer uses.

Both yield the :class:`MotionClip` shape every other loader yields:

* ``root_quat`` is **xyzw** (``MotionClip``'s convention, shared with
  ``amp_legged_gym``, ``loco_mujoco`` and ``task_mimic``). The bytes are wxyz
  — MuJoCo's free-joint order — and are reordered once here with
  ``[:, [1, 2, 3, 0]]``; nothing is normalised, so the values are the file's.
* ``joint_vel`` is the package's array (the qpos loader takes the forward
  difference the package writer would have written).
* ``lin_vel`` / ``ang_vel`` are **body-frame** root rates by finite
  difference, the same derivation and the same helpers as ``lafan_g1`` so
  the env-side AMP readers (``root_lin_vel_b`` / ``root_ang_vel_b``) see one
  frame convention from every format.

Columns are the robot's own joints, named in ``metadata["joint_names"]`` (and,
where the writer knew them, ``metadata["joint_addresses"]``). There is no IR
role table for these formats: ``ir_roles`` stays empty, the IR-role gate skips
them, and consumers route by joint name — the robot the package was written
for, which ``manifest.target_robot`` names explicitly.

``amp_obs_dim`` is the width of the layout this payload can supply without
toe positions — joint_pos(N) + base_lin_vel_local(3) + base_ang_vel_local(3)
+ joint_vel(N) + root_height(1) — a marker that the clip carries an AMP
payload; ``MotionAmpData`` measures the selected layout itself.

AMP style data from a package (project_upgrade_design.md §5.7.8 F11): every AMP
observation term is read from the package's own arrays — ``joint_pos`` /
``joint_vel`` as written, the root rates and height from ``root_pos`` /
``root_quat``, and the per-foot ``toe_pos_local`` from ``body_pos_w`` /
``body_quat_w`` by :func:`toe_positions_from_bodies`, the same derivation the
env side applies to the simulator's bodies. The columns are the package's, so
the discriminator's joint order is the address map the compile froze from the
manifest, and the quadruped sagittal mirror (a canonical-column table) does not
apply to them (:data:`NAMED_COLUMN_FORMATS`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Union

import numpy as np

from application.training.motion.clip import MotionClip
from application.training.motion.contract import (
    CONTRACT_SCHEMA_VERSION,
    ReferenceMotionContract,
    SourceInfo,
    validate_contract,
)
from application.training.motion.labels import infer_task_tag
from application.training.motion.loaders.base import LoaderError, MotionLoader
from application.training.motion.loaders.lafan_g1 import (
    _body_angular_velocity,
    _finite_diff,
    _quat_rotate_inverse_xyzw,
)
from application.training.motion.normalizer import normalize_motion_clip
from application.training.motion.package import (
    FREE_ROOT_QPOS,
    MotionPackageError,
    forward_difference,
    read_motion_npz,
    read_motion_package,
    read_qpos_npz,
)


#: wxyz (bytes) → xyzw (MotionClip).
_WXYZ_TO_XYZW = [1, 2, 3, 0]

#: Formats whose columns are the robot's own joints, named by the clip itself rather than a format-wide order.
NAMED_COLUMN_FORMATS = ("unitport_motion", "mujoco_qpos_npz")

#: The foot order of the AMP ``toe_pos_local`` term (``application.training.amp.obs_terms.CANONICAL_QUAD_LEGS``).
TOE_LEGS = ("FL", "FR", "RL", "RR")


def _rotate_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate vectors ``v`` (..., 3) by unit quaternions ``q`` (..., 4, wxyz)."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * np.cross(xyz, v)
    return v + w * t + np.cross(xyz, t)


def toe_positions_from_bodies(clip: MotionClip, foot_frames: Any = None) -> np.ndarray:
    """``(F, 3 * 4)`` foot positions in the base frame, FL/FR/RL/RR, from a package's body arrays.

    The expert half of the AMP ``toe_pos_local`` term, derived as the env half derives it from the simulator
    (``obs_terms._toe_pos_local_env``): each foot is its carrier body's position plus the carrier-frame offset the
    compile froze (``foot_frames``, the env cfg's ``UNITPORT_AMP_FOOT_FRAMES``; without it the body named
    ``<leg>_foot`` or ``<leg>_toe`` at its origin), taken relative to the root and rotated into the root frame.
    Raises :exc:`LoaderError` naming what the package lacks.
    """
    md = clip.metadata or {}
    bodies = list(md.get("bodies") or [])
    pos, quat = md.get("body_pos_w"), md.get("body_quat_w")
    if not bodies or pos is None or quat is None or clip.root_pos is None or clip.root_quat is None:
        raise LoaderError(f"amp_clip_bodies_missing: motion package {clip.name!r} carries no body poses, so its "
                          f"foot positions cannot be derived")
    if foot_frames is not None and set(foot_frames) != set(TOE_LEGS):
        raise LoaderError("AMP foot frames must name exactly FL/FR/RL/RR")
    pos = np.asarray(pos, dtype=np.float64)
    quat = np.asarray(quat, dtype=np.float64)
    feet = []
    for leg in TOE_LEGS:
        if foot_frames is not None:
            name, offset = foot_frames[leg]["body_name"], foot_frames[leg]["position_local"]
            hits = [i for i, b in enumerate(bodies) if b == name]
        else:
            name, offset = f"{leg}_foot|{leg}_toe", [0.0, 0.0, 0.0]
            hits = [i for i, b in enumerate(bodies) if b in (f"{leg}_foot", f"{leg}_toe")]
        if len(hits) != 1:
            raise LoaderError(f"amp_clip_bodies_missing: motion package {clip.name!r} has no unique {leg} foot body "
                              f"({name}) among its bodies")
        q = quat[:, hits[0]]
        q = q / np.linalg.norm(q, axis=-1, keepdims=True)
        off = np.broadcast_to(np.asarray(offset, dtype=np.float64), q.shape[:-1] + (3,))
        feet.append(pos[:, hits[0]] + _rotate_wxyz(q, off))
    feet_w = np.stack(feet, axis=1)
    root = np.asarray(clip.root_quat, dtype=np.float64)[:, [3, 0, 1, 2]]
    root = root / np.linalg.norm(root, axis=-1, keepdims=True)
    inverse = np.concatenate((root[:, :1], -root[:, 1:]), axis=-1)
    rel = feet_w - np.asarray(clip.root_pos, dtype=np.float64)[:, None, :]
    local = _rotate_wxyz(np.repeat(inverse[:, None, :], len(TOE_LEGS), axis=1), rel)
    return local.reshape(local.shape[0], -1).astype(np.float32)


def _amp_width(n_joints: int) -> int:
    return n_joints + 3 + 3 + n_joints + 1


def _build_contract(
    loader: MotionLoader,
    *,
    path: Path,
    name: str,
    fps: float,
    loop: str,
    root_pos: np.ndarray,
    root_quat_wxyz: np.ndarray,
    joint_pos: np.ndarray,
    joint_vel: np.ndarray,
    metadata: Dict[str, Any],
    target_sku: str,
    target_family: str,
) -> ReferenceMotionContract:
    root_quat = np.asarray(root_quat_wxyz, dtype=np.float32)[:, _WXYZ_TO_XYZW].copy()
    vw = _finite_diff(np.asarray(root_pos, dtype=np.float64), fps)
    lin_vel = _quat_rotate_inverse_xyzw(root_quat.astype(np.float64), vw)
    ang_vel = _body_angular_velocity(root_quat.astype(np.float64), fps)
    n = int(joint_pos.shape[1])
    clip = MotionClip(
        name=name,
        format_id=loader.format_id,
        fps=float(fps),
        loop_mode="wrap" if loop == "loop" else "clamp",
        motion_weight=1.0,
        task_tag=infer_task_tag(name),
        root_pos=np.asarray(root_pos, dtype=np.float32).copy(),
        root_quat=root_quat,
        joint_pos=np.asarray(joint_pos, dtype=np.float32).copy(),
        joint_vel=np.asarray(joint_vel, dtype=np.float32).copy(),
        lin_vel=lin_vel.astype(np.float32),
        ang_vel=ang_vel.astype(np.float32),
        amp_obs_dim=_amp_width(n),
        metadata=dict(metadata, source_path=str(path.resolve()), source_format=loader.format_id),
    )
    clip = normalize_motion_clip(clip, override=None)
    contract = ReferenceMotionContract(
        schema_version=CONTRACT_SCHEMA_VERSION,
        consumption_mode=loader.default_consumption_mode,
        clip=clip,
        source_info=SourceInfo(source_path=str(path.resolve())),
        target_family=target_family,
        target_sku=target_sku,
    )
    validate_contract(contract)
    return contract


class MotionPackageLoader(MotionLoader):
    """Load a ``unitport.motion/v1`` package (directory, manifest.json or motion.npz)."""

    format_id = "unitport_motion"

    def __init__(self, manifest: Any = None) -> None:
        #: A manifest frozen elsewhere (the compiled run): ``motion.npz`` is then read on its own against it.
        self.manifest = manifest

    def load(
        self,
        path: Union[Path, str],
        *,
        target_sku: str,
        target_family: str,
    ) -> ReferenceMotionContract:
        p = Path(path)
        try:
            if self.manifest is not None and p.is_file() and p.name != "manifest.json":
                pkg, npz = read_motion_npz(p, self.manifest), p
            else:
                pkg = read_motion_package(p)
                npz = pkg.root / "motion.npz"
        except MotionPackageError as exc:
            raise LoaderError(f"MotionPackageLoader: {exc}") from exc
        a = pkg.arrays
        metadata: Dict[str, Any] = {
            "joint_names": pkg.joint_names,
            "joint_addresses": pkg.joint_addresses,
            "target_robot": dict(pkg.manifest["target_robot"]),
            "motion_source": dict(pkg.manifest["source"]),
            "motion_sha256": pkg.manifest["sha256"]["motion.npz"],
            "stats": pkg.manifest.get("stats"),
        }
        if pkg.beats is not None:
            metadata["beats"] = pkg.beats.copy()
        if pkg.bodies:
            metadata["bodies"] = pkg.bodies
            metadata["body_pos_w"] = a["body_pos_w"].copy()
            metadata["body_quat_w"] = a["body_quat_w"].copy()
        return _build_contract(
            self, path=npz, name=pkg.root.name, fps=pkg.fps, loop=pkg.loop,
            root_pos=a["root_pos"], root_quat_wxyz=a["root_quat"],
            joint_pos=a["joint_pos"], joint_vel=a["joint_vel"], metadata=metadata,
            target_sku=target_sku, target_family=target_family)


class QposNpzLoader(MotionLoader):
    """Load a qpos-style ``.npz`` (free root qpos + ``joint_names`` + ``fps``) without converting it first."""

    format_id = "mujoco_qpos_npz"

    def load(
        self,
        path: Union[Path, str],
        *,
        target_sku: str,
        target_family: str,
    ) -> ReferenceMotionContract:
        p = Path(path)
        if not p.is_file():
            raise LoaderError(f"QposNpzLoader: file not found: {p}")
        try:
            d = read_qpos_npz(p)
        except MotionPackageError as exc:
            raise LoaderError(f"QposNpzLoader: {exc}") from exc
        q = np.asarray(d["qpos"], dtype=np.float32)
        joint_pos = q[:, FREE_ROOT_QPOS:]
        metadata: Dict[str, Any] = {"joint_names": list(d["joint_names"]),
                                    "joint_addresses": [None] * len(d["joint_names"])}
        if d["beats"] is not None:
            metadata["beats"] = np.asarray(d["beats"], dtype=np.float32).copy()
        if d["bpm"] is not None:
            metadata["bpm"] = d["bpm"]
        return _build_contract(
            self, path=p, name=p.stem, fps=d["fps"], loop="none",
            root_pos=q[:, 0:3], root_quat_wxyz=q[:, 3:FREE_ROOT_QPOS],
            joint_pos=joint_pos, joint_vel=forward_difference(joint_pos, d["fps"]),
            metadata=metadata, target_sku=target_sku, target_family=target_family)


__all__: List[str] = ["MotionPackageLoader", "QposNpzLoader", "NAMED_COLUMN_FORMATS", "TOE_LEGS",
                       "toe_positions_from_bodies"]
