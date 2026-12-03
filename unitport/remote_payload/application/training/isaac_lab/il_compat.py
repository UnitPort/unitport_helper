"""The ONE trainer-side module that knows Isaac Lab 2.3 and 3.0 differ (isaaclab_targets_design.md IT-D5).

Everything else in the training payload is written once, in Isaac Lab 3.0
terms, and routes each generation-dependent touch of the simulator through a
function here. Our own code is canonical **(x, y, z, w)** for quaternions
everywhere; the conversion happens only at the simulator boundary, and it is
the identity on 3.0.

What differs, and where it is answered:

* data properties: ProxyArray on 3.0 (``.torch``), plain tensors on 2.3 -> ``t``
* quaternion order: (x,y,z,w) on 3.0, (w,x,y,z) on 2.3 -> ``quat_from_sim`` /
  ``quat_to_sim`` / ``pose_from_sim`` / ``pose_to_sim`` and the readers below
* full resets pass ``env_ids=slice(None)`` on 3.0 -> ``env_ids_tensor``
* writes: the legacy ``write_*_to_sim`` names exist on 2.3 and forward on 3.0,
  so they are the portable spelling; the two names 2.3 lacks are wrapped
  (``write_root_com_velocity``, ``set_forces_and_torques``)
* applied effort, body masses, contact-sensor names, the physics backend name

Importing this module never imports Isaac Lab; the generation is read from the
installed distribution metadata the first time it is asked for.
"""
from __future__ import annotations

import os
from typing import Any, Optional

__all__ = [
    "generation", "is_il2", "check_compiled_for", "t",
    "quat_from_sim", "quat_to_sim", "pose_from_sim", "pose_to_sim",
    "root_quat_w", "root_pose_w", "root_state_w", "body_quat_w", "body_pose_w", "body_state_w",
    "default_root_state", "env_ids_tensor", "write_root_pose", "write_root_velocity",
    "write_root_state", "write_root_com_velocity", "set_forces_and_torques",
    "applied_effort", "body_masses", "backend_name", "as_float",
]

_GEN: Optional[str] = None


def _targets():
    try:
        from application.training import isaac_lab_targets as mod
    except ImportError:  # loaded beside the payload root
        import importlib.util as ilu
        import pathlib
        p = pathlib.Path(__file__).resolve().parents[1] / "isaac_lab_targets.py"
        spec = ilu.spec_from_file_location("_up_isaac_lab_targets", p)
        mod = ilu.module_from_spec(spec)  # type: ignore[arg-type]
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def generation() -> str:
    """The installed Isaac Lab generation (``il3`` / ``il2``), measured once.

    ``UNITPORT_ISAAC_LAB_GENERATION`` overrides the measurement only for a test
    harness that has no Isaac Lab installed.
    """
    global _GEN
    if _GEN is None:
        forced = os.environ.get("UNITPORT_ISAAC_LAB_GENERATION", "").strip()
        tg = _targets()
        if forced:
            _GEN = tg.normalize(forced)
        else:
            import importlib.util as ilu
            if ilu.find_spec("isaaclab") is None and ilu.find_spec("isaaclab_physx") is None:
                # Nothing importable: a harness, or a dist-info an uninstall left behind. Never a guess of 2.3.
                _GEN = tg.DEFAULT_TARGET
            else:
                try:
                    from importlib.metadata import version
                    _GEN = tg.generation_of(version("isaaclab"))
                except tg.TargetError:
                    raise
                except Exception:  # noqa: BLE001 - no metadata: the 3.0 split packages decide
                    _GEN = tg.IL3 if ilu.find_spec("isaaclab_physx") is not None else tg.IL2
    return _GEN


def is_il2() -> bool:
    return generation() == "il2"


def check_compiled_for(target: Optional[str]) -> None:
    """Refuse a configuration compiled for the other generation, before anything is built."""
    if not target:
        return
    tg = _targets()
    want, have = tg.normalize(target), generation()
    if want != have:
        raise RuntimeError(
            f"This run was compiled for {tg.display(want)}, but this machine runs "
            f"{tg.display(have)}. Start the run again so it is compiled for {tg.display(have)}.")


# -- tensors -----------------------------------------------------------------

def t(x: Any) -> Any:
    """A torch view of a data property: ProxyArray -> ``.torch``; warp array -> torch; tensor as is."""
    view = getattr(x, "torch", None)
    if view is not None:
        return view
    if x is not None and type(x).__module__.startswith("warp"):
        import warp as wp
        return wp.to_torch(x)
    return x


def as_float(x: Any) -> float:
    """``extras`` values became 0-d tensors on 3.0."""
    item = getattr(x, "item", None)
    return float(item() if callable(item) else x)


# -- quaternions -------------------------------------------------------------

def quat_from_sim(q):
    """Simulator quaternion -> canonical (x,y,z,w). Works on torch tensors and numpy arrays."""
    if not is_il2():
        return q
    return q[..., [1, 2, 3, 0]]


def quat_to_sim(q):
    """Canonical (x,y,z,w) -> the simulator's order."""
    if not is_il2():
        return q
    return q[..., [3, 0, 1, 2]]


def _cat(parts, like):
    if hasattr(like, "new_tensor") or type(like).__module__.startswith("torch"):
        import torch
        return torch.cat(parts, dim=-1)
    import numpy as np
    return np.concatenate(parts, axis=-1)


def pose_from_sim(p):
    """(..., 7+) pos+quat[+rest] from the simulator -> canonical quaternion order."""
    if not is_il2():
        return p
    return _cat([p[..., :3], quat_from_sim(p[..., 3:7]), p[..., 7:]], p)


def pose_to_sim(p):
    if not is_il2():
        return p
    return _cat([p[..., :3], quat_to_sim(p[..., 3:7]), p[..., 7:]], p)


def root_quat_w(asset):
    return quat_from_sim(t(asset.data.root_quat_w))


def root_pose_w(asset):
    return pose_from_sim(t(asset.data.root_pose_w))


def root_state_w(asset):
    return pose_from_sim(t(asset.data.root_state_w))


def body_quat_w(asset):
    return quat_from_sim(t(asset.data.body_quat_w))


def body_pose_w(asset):
    return pose_from_sim(t(asset.data.body_pose_w))


def body_state_w(asset):
    return pose_from_sim(t(asset.data.body_state_w))


def default_root_state(asset):
    """(N, 13) default root state, canonical quaternion order.

    3.0 GA split it into ``default_root_pose`` / ``default_root_vel``; 2.3 and
    the 3.0 beta carried ``default_root_state``.
    """
    d = asset.data
    pose = getattr(d, "default_root_pose", None)
    if pose is not None:
        import torch
        return pose_from_sim(torch.cat([t(pose), t(d.default_root_vel)], dim=-1))
    return pose_from_sim(t(d.default_root_state))


# -- env ids and writes --------------------------------------------------------

def env_ids_tensor(env_ids, num_envs: int, device):
    """``None`` / ``slice`` / list / tensor -> a long tensor of env indices."""
    import torch
    if env_ids is None or isinstance(env_ids, slice):
        return torch.arange(num_envs, device=device, dtype=torch.long)[env_ids if isinstance(env_ids, slice) else slice(None)]
    if isinstance(env_ids, torch.Tensor):
        return env_ids.to(device=device, dtype=torch.long)
    return torch.as_tensor(list(env_ids), device=device, dtype=torch.long)


def write_root_pose(asset, pose, env_ids=None) -> None:
    """Canonical (N, 7) pose; the legacy name exists on 2.3 and forwards on 3.0."""
    asset.write_root_pose_to_sim(pose_to_sim(pose), env_ids=env_ids)


def write_root_velocity(asset, vel, env_ids=None) -> None:
    asset.write_root_velocity_to_sim(vel, env_ids=env_ids)


def write_root_state(asset, state, env_ids=None) -> None:
    """Canonical (N, 13) state written as pose + velocity."""
    write_root_pose(asset, state[..., :7], env_ids)
    write_root_velocity(asset, state[..., 7:13], env_ids)


def write_root_com_velocity(asset, vel, env_ids=None) -> None:
    fn = getattr(asset, "write_root_com_velocity_to_sim_index", None)
    if fn is not None:
        fn(root_velocity=vel, env_ids=env_ids)
    else:
        asset.write_root_com_velocity_to_sim(vel, env_ids=env_ids)


def set_forces_and_torques(asset, forces, torques, body_ids=None, env_ids=None, is_global: bool = False) -> None:
    """External wrench on bodies. 3.0: the wrench composer; 2.3: ``set_external_force_and_torque``."""
    composer = getattr(asset, "permanent_wrench_composer", None)
    fn = getattr(composer, "set_forces_and_torques_index", None) if composer is not None else None
    if fn is not None:
        fn(forces=forces, torques=torques, body_ids=body_ids, env_ids=env_ids, is_global=is_global)
        return
    # 2.3: persistent until changed, which is what the 3.0 permanent composer is.
    asset.set_external_force_and_torque(forces, torques, body_ids=body_ids, env_ids=env_ids,
                                        is_global=is_global)


# -- reads that moved ------------------------------------------------------------

def applied_effort(asset):
    """Per-joint applied effort: ``actuators.applied_effort`` view on 3.0, ``applied_torque`` on 2.3."""
    d = asset.data
    for name in ("applied_effort", "applied_torque"):
        v = getattr(d, name, None)
        if v is not None:
            return t(v)
    raise AttributeError("articulation data exposes no applied effort")


def body_masses(asset):
    """(N, B) body masses on the articulation's device."""
    d = asset.data
    m = getattr(d, "body_mass", None)
    if m is not None:
        return t(m)
    view = getattr(asset, "root_physx_view", None)
    if view is not None:
        return view.get_masses().to(asset.device)
    raise AttributeError("articulation exposes no body masses")


def backend_name(env=None) -> str:
    """``newton`` / ``physx`` for the running simulation (2.3 has PhysX alone)."""
    if is_il2():
        return "physx"
    sim = getattr(env, "sim", None) if env is not None else None
    if sim is None:
        try:
            from isaaclab.sim import SimulationContext
            sim = SimulationContext.instance()
        except Exception:  # noqa: BLE001
            sim = None
    manager = getattr(sim, "physics_manager", None)
    if isinstance(manager, str):  # a lazy "module:Class" string on 3.0
        try:
            from isaaclab.utils.string import string_to_callable
            manager = string_to_callable(str(manager))
        except Exception:  # noqa: BLE001
            return "newton" if "newton" in str(manager).lower() else "physx"
    if isinstance(manager, type) and any(c.__name__ == "NewtonManager" for c in manager.__mro__):
        return "newton"
    return "physx"


def usd_composition_errors(stage) -> list:
    """Every composition error on ``stage``.

    ``UsdStage.GetCompositionErrors`` is on Lab 3.0's USD; measured absent from Isaac Sim 5.1
    (Lab 2.3, USD 24.05) on 2026-11-03, where each prim index still keeps its own errors."""
    getter = getattr(stage, "GetCompositionErrors", None)
    if getter is not None:
        return list(getter())
    from pxr import Usd  # noqa: PLC0415

    errors, seen = [], set()
    for prim in Usd.PrimRange.Stage(stage, Usd.PrimAllPrimsPredicate):
        for err in prim.GetPrimIndex().localErrors:
            key = (type(err).__name__, str(err))
            if key not in seen:
                seen.add(key)
                errors.append(err)
    return errors


def physx_body_layout(stage, out_path) -> Optional[dict]:
    """A PhysX-layout copy of a robot whose rigid bodies are nested inside one another.

    The MJCF conversion nests each link under its parent link, as MuJoCo does. Newton (Lab 3.0)
    reads that; PhysX on Isaac Sim 5.1 (Lab 2.3) builds no joints from it (measured 2026-11-03:
    "missing xformstack reset when child of another enabled rigid body"). The copy moves every
    rigid body to a child of the default prim with its root-relative transform and remaps every
    relationship target. World frames are unchanged, so joint frames, masses and geometry are
    the source's own. Returns None when no body is nested (nothing written)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics  # noqa: PLC0415

    root = stage.GetDefaultPrim()
    bodies = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]

    def nested(prim):
        node = prim.GetParent()
        while node and node != root and not node.IsPseudoRoot():
            if node.HasAPI(UsdPhysics.RigidBodyAPI):
                return True
            node = node.GetParent()
        return False

    if not any(nested(b) for b in bodies):
        return None
    cache = UsdGeom.XformCache()
    rel = {b.GetPath(): cache.ComputeRelativeTransform(b, root)[0] for b in bodies}
    world = {b.GetPath(): cache.GetLocalToWorldTransform(b) for b in bodies}
    moves = {}
    for b in bodies:
        new = root.GetPath().AppendChild(b.GetName())
        if new in moves.values() or (stage.GetPrimAtPath(new) and new != b.GetPath()):
            raise RuntimeError(f"PhysX layout: two rigid bodies would share the path {new}")
        moves[b.GetPath()] = new
    layer = stage.Flatten()
    for old in sorted(moves, key=lambda p: p.pathElementCount, reverse=True):
        new = moves[old]
        if old == new:
            continue
        if not Sdf.CopySpec(layer, old, layer, new):
            raise RuntimeError(f"PhysX layout: could not move {old}")
        parent = layer.GetPrimAtPath(old.GetParentPath())
        del parent.nameChildren[old.name]
    ordered = sorted(moves, key=lambda p: p.pathElementCount, reverse=True)

    def remap(path):
        for old in ordered:
            if path.HasPrefix(old):
                return path.ReplacePrefix(old, moves[old])
        return path

    def fix(spec):
        for prop in spec.properties:
            if isinstance(prop, Sdf.RelationshipSpec):
                items = list(prop.targetPathList.GetAddedOrExplicitItems())
                if any(remap(t) != t for t in items):
                    prop.targetPathList.ClearEdits()
                    prop.targetPathList.explicitItems = [remap(t) for t in items]
            elif isinstance(prop, Sdf.AttributeSpec):
                items = list(prop.connectionPathList.GetAddedOrExplicitItems())
                if any(remap(t) != t for t in items):
                    prop.connectionPathList.ClearEdits()
                    prop.connectionPathList.explicitItems = [remap(t) for t in items]
        for child in spec.nameChildren:
            fix(child)

    for top in layer.rootPrims:
        fix(top)
    for old, new in moves.items():
        spec = layer.GetPrimAtPath(new)
        for prop in list(spec.properties):
            if prop.name.startswith("xformOp:") or prop.name == "xformOpOrder":
                spec.RemoveProperty(prop)
        op = Sdf.AttributeSpec(spec, "xformOp:transform", Sdf.ValueTypeNames.Matrix4d)
        op.default = Gf.Matrix4d(rel[old])
        order = Sdf.AttributeSpec(spec, "xformOpOrder", Sdf.ValueTypeNames.TokenArray,
                                  variability=Sdf.VariabilityUniform)
        order.default = ["xformOp:transform"]
    layer.Export(str(out_path))
    check = Usd.Stage.Open(str(out_path))
    after = UsdGeom.XformCache()
    for old, new in moves.items():
        prim = check.GetPrimAtPath(new)
        if not prim or not prim.HasAPI(UsdPhysics.RigidBodyAPI) or nested(prim):
            raise RuntimeError(f"PhysX layout: {new} is not a top-level rigid body")
        got = after.GetLocalToWorldTransform(prim)
        if any(abs(got[i][j] - world[old][i][j]) > 1e-6 for i in range(4) for j in range(4)):
            raise RuntimeError(f"PhysX layout: {new} moved in the world frame")
    for prim in check.Traverse():
        if prim.IsA(UsdPhysics.Joint):
            joint = UsdPhysics.Joint(prim)
            for r in (joint.GetBody0Rel(), joint.GetBody1Rel()):
                for t in r.GetTargets():
                    if not check.GetPrimAtPath(t).HasAPI(UsdPhysics.RigidBodyAPI):
                        raise RuntimeError(f"PhysX layout: joint {prim.GetPath()} targets {t}, not a rigid body")
    return {"bodies": len(moves), "moved": sum(1 for o, n in moves.items() if o != n), "path": str(out_path)}
