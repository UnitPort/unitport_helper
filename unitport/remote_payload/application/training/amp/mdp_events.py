# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0

"""AMP Reference-State Initialization (RSI) — Isaac Lab MDP event.

RSI resets each env to a randomly sampled frame of the expert mocap
(root pose + velocity + joint state) instead of a fixed default pose
plus uniform noise. Without RSI, early-training policy trajectories
barely overlap the expert distribution — the discriminator saturates
at ~1.00 acc from iter 0 and gives the policy essentially no gradient.
With RSI, every episode starts mid-gait inside the expert manifold,
so the disc immediately sees informative policy-vs-expert pairs.

Module layout
-------------
- ``register_rsi_pool`` / ``get_rsi_pool`` / ``clear_rsi_pools`` —
  main-venv-safe registry helpers, no torch at module scope.
- ``reset_from_reference_motion`` — Isaac Lab ``EventTermCfg(mode="reset")``
  callback. Imports torch lazily and calls the asset ``write_*_to_sim``
  API, so it is only invocable inside the Isaac Sim venv. Unit tests
  that exercise the module (e.g. ``tests/unit/test_rsi_pool.py``) touch
  the registry only, never this function.

Lifecycle
---------
1. Launcher builds the numpy pool via
   ``data_provider.build_rsi_pool(amp_data.clips, n_frames=N)`` and
   calls :func:`register_rsi_pool` under the pool_id string that the
   compiler baked into the generated ``EventCfg`` (default
   ``"default"``).
2. Isaac Lab's EventManager invokes :func:`reset_from_reference_motion`
   with the env, the env_ids to reset, and the pool_id from the
   EventTerm params. Missing pool → warn once and no-op so test /
   sanity runs don't hard-crash.
3. Joint permutation is resolved from
   ``amp_obs_terms.resolve_canonical_joint_perm`` (shared with the AMP
   obs extractor) and cached per articulation id so the first reset
   pays the resolve cost and subsequent resets are O(1).
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Module-level state
# ---------------------------------------------------------------------------


#: Pool field → expected column width. Fixed-width root fields pin their
#: dim; the two ``*_canonical`` joint fields use ``None`` = "any positive
#: width, but both must agree" so the pool is morphology-agnostic
#: (12 quadruped / 29 G1 / …). Pinning 12 here was part of the pre-2026-06
#: quadruped-only AMP lock.
_POOL_SCHEMA: Tuple[Tuple[str, Optional[int]], ...] = (
    ("root_pos", 3),
    ("root_quat_wxyz", 4),
    ("root_lin_vel_w", 3),
    ("root_ang_vel_w", 3),
    ("joint_pos_canonical", None),
    ("joint_vel_canonical", None),
)

_RSI_POOLS: Dict[str, Dict[str, np.ndarray]] = {}
#: Device-cached torch copies of the numpy pool. Key = (pool_id, str(device));
#: value = dict with the same keys as the numpy pool but float32 tensors on
#: the target device. Populated lazily on first reset.
_TORCH_POOL_CACHE: Dict[Tuple[str, str], Dict[str, Any]] = {}
_WARNED_MISSING: set = set()
#: Joint-perm cache keyed on ``id(articulation)``. Avoids re-walking
#: joint_names every reset call.
_JOINT_PERM_CACHE: Dict[int, Any] = {}


# ---------------------------------------------------------------------------
# Registry helpers (main-venv safe — no torch)
# ---------------------------------------------------------------------------


def register_rsi_pool(pool_id: str, pool: Dict[str, np.ndarray]) -> None:
    """Register a numpy pool under ``pool_id``.

    Re-registering the same pool_id invalidates any cached torch copies so
    a restart-and-reload cycle picks up fresh frames without a process
    restart.
    """
    if not isinstance(pool_id, str) or not pool_id:
        raise ValueError(f"register_rsi_pool: pool_id must be a non-empty str, got {pool_id!r}")
    if not isinstance(pool, dict):
        raise TypeError(f"register_rsi_pool: pool must be a dict, got {type(pool).__name__}")

    expected = {k for k, _ in _POOL_SCHEMA}
    missing = expected - set(pool.keys())
    extra = set(pool.keys()) - expected
    if missing or extra:
        raise ValueError(
            f"register_rsi_pool: pool keys mismatch. missing={sorted(missing)} "
            f"extra={sorted(extra)}. Expected exactly {sorted(expected)}."
        )

    n_frames: Optional[int] = None
    joint_dim: Optional[int] = None
    cleaned: Dict[str, np.ndarray] = {}
    for key, expected_dim in _POOL_SCHEMA:
        arr = np.asarray(pool[key], dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(
                f"register_rsi_pool: field {key!r} has shape {arr.shape}, "
                f"expected a 2-D (N, dim) array."
            )
        if expected_dim is None:
            # Variable-width joint field: any positive width, but the two
            # joint fields (pos/vel) must agree on it.
            if arr.shape[1] <= 0:
                raise ValueError(
                    f"register_rsi_pool: field {key!r} has width "
                    f"{arr.shape[1]}; need a positive joint count."
                )
            if joint_dim is None:
                joint_dim = arr.shape[1]
            elif arr.shape[1] != joint_dim:
                raise ValueError(
                    f"register_rsi_pool: joint field {key!r} has width "
                    f"{arr.shape[1]}, but another joint field declared "
                    f"{joint_dim}. joint_pos/joint_vel must share a DoF."
                )
        elif arr.shape[1] != expected_dim:
            raise ValueError(
                f"register_rsi_pool: field {key!r} has shape {arr.shape}, "
                f"expected (N, {expected_dim})."
            )
        if n_frames is None:
            n_frames = arr.shape[0]
        elif arr.shape[0] != n_frames:
            raise ValueError(
                f"register_rsi_pool: field {key!r} has N={arr.shape[0]}, "
                f"expected N={n_frames} (must match across all fields)."
            )
        cleaned[key] = arr

    if not n_frames:
        raise ValueError("register_rsi_pool: pool is empty (N=0)")

    _RSI_POOLS[pool_id] = cleaned
    # Drop any stale torch copies for this pool_id across devices.
    stale_keys = [k for k in _TORCH_POOL_CACHE if k[0] == pool_id]
    for k in stale_keys:
        _TORCH_POOL_CACHE.pop(k, None)
    _WARNED_MISSING.discard(pool_id)


def get_rsi_pool(pool_id: str) -> Optional[Dict[str, np.ndarray]]:
    return _RSI_POOLS.get(pool_id)


def clear_rsi_pools() -> None:
    _RSI_POOLS.clear()
    _TORCH_POOL_CACHE.clear()
    _WARNED_MISSING.clear()
    _JOINT_PERM_CACHE.clear()


# ---------------------------------------------------------------------------
# Isaac Lab event callback
# ---------------------------------------------------------------------------


def _ensure_torch_pool(pool_id: str, device: Any) -> Optional[Dict[str, Any]]:
    """Return a device-resident torch view of the pool, or None if missing."""
    import torch as _torch
    from application.training.amp.utils.torch_bridge import as_torch, torch_device
    device = torch_device(device)
    cache_key = (pool_id, str(device))
    cached = _TORCH_POOL_CACHE.get(cache_key)
    if cached is not None:
        return cached
    pool = _RSI_POOLS.get(pool_id)
    if pool is None:
        return None
    converted = {
        key: _torch.as_tensor(arr, dtype=_torch.float32, device=device)
        for key, arr in pool.items()
    }
    _TORCH_POOL_CACHE[cache_key] = converted
    return converted


def _resolve_joint_perm_from_env(env: Any, asset_cfg: Any) -> Any:
    import torch as _torch
    from application.training.amp.utils.torch_bridge import as_torch, torch_device
    # Family-keyed dispatcher — the SAME perm source the env-side AMP obs
    # readers use, so RSI writes land in the joint order the discriminator
    # expects (quadruped 12 / humanoid N). The launcher pins the family via
    # obs_terms.set_amp_obs_family() before any reset fires.
    from application.training.amp.obs_terms import resolve_amp_joint_perm

    articulation = env.scene[asset_cfg.name]
    key = id(articulation)
    cached = _JOINT_PERM_CACHE.get(key)
    if cached is not None:
        return cached
    perm_list = resolve_amp_joint_perm(articulation)
    device = as_torch(articulation.data.joint_pos).device
    perm = _torch.as_tensor(perm_list, dtype=_torch.long, device=device)
    _JOINT_PERM_CACHE[key] = perm
    return perm


def _coerce_env_ids(env: Any, env_ids: Any) -> Any:
    import torch as _torch
    from application.training.amp.utils.torch_bridge import as_torch, torch_device
    device = torch_device(env.device)
    if env_ids is None:
        return _torch.arange(env.num_envs, device=device, dtype=_torch.long)
    if isinstance(env_ids, slice):
        return _torch.arange(env.num_envs, device=device, dtype=_torch.long)[env_ids]
    if isinstance(env_ids, _torch.Tensor) or hasattr(env_ids, "torch") or hasattr(env_ids, "__dlpack__"):
        return as_torch(env_ids).to(device=device, dtype=_torch.long).reshape(-1)
    return _torch.as_tensor(env_ids, device=device, dtype=_torch.long).reshape(-1)


_RSI_FIELDS = ("root_pos", "root_quat_wxyz", "root_lin_vel_w", "root_ang_vel_w",
               "joint_pos_canonical", "joint_vel_canonical")


_MOVE_POOL_PREFIX = "move:"


def rsi_pool_id(item_id: str) -> str:
    """The pool id a movement's reference frames are registered under.

    ONE RULE, ONE PLACE. The launcher registers with it and the reset event
    looks up with it, so neither carries a map of the other's ids and the
    emitter needs to pass no table at all. A movement with no pool under this
    name simply has no reference — which is a legal shape (Stand, and any
    movement the canvas left unbound), not a missing entry.
    """
    return _MOVE_POOL_PREFIX + str(item_id)


def _velocity_term(env: Any):
    """The velocity command term, or ``None`` if this env has none."""
    try:
        return env.command_manager.get_term("base_velocity")
    except Exception:  # noqa: BLE001 - absence is a legal shape, not an error
        return None


def has_per_movement_pools() -> bool:
    """Whether any movement registered a reference pool of its own.

    THE REGISTRATION IS THE DECLARATION, so nothing has to be emitted into the
    env-cfg alongside it and there is no flag that can disagree with what was
    actually registered. The launcher registers one pool per movement that
    binds a clip; a movement with none simply has no reference, which is the
    legal shape for Stand and for anything the canvas left unbound.
    """
    return any(str(k).startswith(_MOVE_POOL_PREFIX) for k in _RSI_POOLS)


#: The training items a composite pipeline's AMP member owns (``PPORunnerCfg.amp_owned_items``), set by the launcher
#: next to the pools; None outside a composite, which keeps every single-method reset exactly as it was.
_OWNED_ITEMS: Optional[frozenset] = None


def set_owned_items(item_ids: Any) -> None:
    """Restrict reference starts to the AMP member's own categories (training_pipeline_design.md §4.4 item 1)."""
    global _OWNED_ITEMS
    _OWNED_ITEMS = None if item_ids is None else frozenset(str(i) for i in item_ids)


def _owned_indices(names: Any) -> Optional[set]:
    """Sampler indices the AMP member owns; a gait channel (``<item>__<gait>``) belongs to the item it came from."""
    if _OWNED_ITEMS is None:
        return None
    from application.training.amp.tag_router import GROUP_SEP
    return {i for i, name in enumerate(names)
            if str(name) in _OWNED_ITEMS or str(name).split(GROUP_SEP)[0] in _OWNED_ITEMS}


def _pick_frames(env: Any, env_ids_long: Any, n: int, pool_t: Any,
                 per_movement: bool):
    """``(fields, covered)`` — each env's reference frame, from ITS movement.

    ``covered`` is the envs that HAVE a reference to be started on. With
    ``per_movement`` off every env is covered and the frames come from the
    whole-clip pool, which is the pre-existing behaviour bit for bit.

    The movement is drawn by the command term (``claim_items``) rather than
    here: that term owns the item weights, and a second draw with a private
    copy of them would pair a forward reference start with a turn command the
    moment the two disagreed — which is the whole defect, re-created one layer
    down.
    """
    import torch as _torch
    from application.training.amp.utils.torch_bridge import torch_device

    dev = torch_device(env.device)
    if not per_movement:
        idx = _torch.randint(0, pool_t["root_pos"].shape[0], (n,), device=dev)
        return ({f: pool_t[f][idx] for f in _RSI_FIELDS},
                _torch.ones((n,), dtype=_torch.bool, device=dev))

    term = _velocity_term(env)
    if term is None or not hasattr(term, "claim_items"):
        # NAME THE CAUSE, not just the symptom. `claim_items` is written into
        # the generated env-cfg by the COMPILER, and this module ships in the
        # training payload — two halves that deploy on different triggers. So
        # the overwhelmingly likely reading of "the term has no claim_items" is
        # not a broken canvas: it is an env-cfg produced by a compile image
        # older than the payload the node has installed. Measured 2026-09-16,
        # that is exactly how this first fired, and the message at the time
        # described the missing method without saying which deployment was
        # behind or what to do about it.
        raise RuntimeError(
            "[UnitPort][AMP][RSI] this env-cfg's velocity command term cannot "
            "draw the movement (no `claim_items`), so a reference start could "
            "only be chosen independently of the command — which is the "
            "contamination per-movement pools exist to remove, and is refused "
            "rather than silently taken.\n"
            "  The usual cause is a deployment split: `claim_items` is emitted "
            "by the COMPILER and this check lives in the training payload. "
            "Re-deploy the compile service (`cd workers/compile && npm run "
            "deploy`) and re-export the canvas, so the env-cfg is as new as the "
            "payload running it. `node _dev_tools/check_compile_deploy.mjs` "
            "compares the two and names which half is behind."
        )
    names = list(getattr(term, "item_ids", []) or [])
    if not names:
        raise RuntimeError(
            "[UnitPort][AMP][RSI] the velocity command term names no movements, "
            "so a drawn item index cannot be turned into a reference pool."
        )
    items = term.claim_items(env_ids_long).to(dev)
    out = {f: _torch.zeros((n,) + tuple(pool_t[f].shape[1:]),
                           dtype=pool_t[f].dtype, device=dev)
           for f in _RSI_FIELDS}
    covered = _torch.zeros((n,), dtype=_torch.bool, device=dev)
    # A composite run: another member's category is never started on a style frame; the AMP member's own follow the
    # single-method rule (its movement's pool, or the whole-clip pool when no movement registered one).
    owned = _owned_indices(names)
    whole = owned is not None and not has_per_movement_pools()
    for index, name in enumerate(names):
        if owned is not None and index not in owned:
            continue
        sub = pool_t if whole else _ensure_torch_pool(rsi_pool_id(name), env.device)
        if sub is None:
            continue          # this movement has no reference: legal, skip
        rows = items == int(index)
        if not bool(rows.any()):
            continue
        k = int(rows.sum())
        idx = _torch.randint(0, sub["root_pos"].shape[0], (k,), device=dev)
        for f in _RSI_FIELDS:
            out[f][rows] = sub[f][idx].to(dtype=out[f].dtype)
        covered = covered | rows
    return out, covered


def reset_from_reference_motion(
    env: Any,
    env_ids: Any,
    asset_cfg: Any,
    pool_id: str = "default",
    rsi_prob: float = 1.0,
    joint_noise: float = 0.0,
) -> None:
    """Isaac Lab MDP event: reset each env in ``env_ids`` onto a frame of the
    reference its movement is bound to.

    Whenever any movement registered a reference pool of its own the isolated
    shape is taken: the movement each env is about to be commanded
    is drawn here (by the command term, which then consumes the draw rather
    than repeating it — the reset events run before ``command_manager.reset``
    on the pinned Isaac Lab, so the answer does not exist yet at this point)
    and the frame comes from that movement's own clip. An env whose movement
    has no reference keeps its ordinary reset: there is nothing to start it on.

    Without it every env draws from ONE pool built from every clip,
    independently of the command. Measured on the shipped Go2 AMP canvas that
    pool was 32% turning frames and 61% travelling frames, so at
    ``rsi_prob=0.2`` about 6.4% of episodes began with ~0.57 rad/s of yaw
    already on the body under a command that was a turn only a third of the
    time — the root LINEAR velocity is written too, so a forward-commanded env
    could equally start at -1 m/s.

    ``pool_id`` stays the whole-clip pool and is what an unconditioned canvas
    (or one whose movements declare no activation) still uses.

    ``rsi_prob < 1.0`` turns this into a stochastic override: per-env
    Bernoulli draws decide which rows get RSI writes and which keep
    whatever the prior reset events (``reset_base`` / ``reset_joints``)
    already set. Skipped rows are NOT written — we subset env_ids BEFORE
    the write rather than writing then undoing, so prior resets persist.

    ``joint_noise`` is a small Gaussian added to joint POSITIONS only
    after the reference write. Applying it to velocities too would
    desync pos/vel energy on a balanced pose and produce fast
    falls; keeping it pos-only matches how legged_gym's AMP code
    treats DR on top of RSI.
    """
    import torch as _torch
    from application.training.amp.utils.torch_bridge import as_torch, torch_device
    from application.training.isaac_lab import il_compat

    pool_t = _ensure_torch_pool(pool_id, env.device)
    if pool_t is None:
        if pool_id not in _WARNED_MISSING:
            _WARNED_MISSING.add(pool_id)
            print(
                f"[UnitPort][AMP][RSI][WARN] pool {pool_id!r} not registered — "
                f"skipping RSI for this reset. Falling back to default reset "
                f"terms. (This warning is printed once per missing pool_id.)",
                flush=True,
            )
        return

    env_ids_long = _coerce_env_ids(env, env_ids)
    n = int(env_ids_long.numel())
    if n == 0:
        return

    asset = env.scene[asset_cfg.name]

    # A composite pipeline (training_pipeline_design.md §4.4 item 1) always claims each resetting env's category, so
    # another member's episode (Recovery, Mimic) is never started on a style frame.
    picked, covered = _pick_frames(env, env_ids_long, n, pool_t,
                                   has_per_movement_pools() or _OWNED_ITEMS is not None)

    root_pos = picked["root_pos"]
    # Apply the per-env world-space origin. Motion clips store root_pos
    # in a local, origin-centered frame (all clips start near [0, 0, ~0.3]
    # and drift as the robot walks forward in clip time). Isaac Lab's
    # ``write_root_pose_to_sim`` expects WORLD-frame coordinates, and
    # ``reset_root_state_uniform`` (which fires before this event) already
    # placed each env at its own ``scene.env_origins[i]`` in the scene
    # grid. If we write the raw clip root_pos here, every RSI-reset env
    # teleports on top of the same world-space coordinate (~origin) — so
    # env 0 lands correctly by accident, and envs 1..N collide / tunnel
    # through neighbouring envs' terrain on step 0, producing the exact
    # NaN-velocity + value-function explosion pattern that crashed Go2
    # AMP runs at ~iter 230. Adding env_origins re-grounds each env in
    # its own cell while preserving the clip's pose/phase information.
    env_origins = as_torch(env.scene.env_origins)[env_ids_long]
    root_pos = root_pos + env_origins
    root_quat_wxyz = picked["root_quat_wxyz"]
    lin_vel = picked["root_lin_vel_w"]
    ang_vel = picked["root_ang_vel_w"]
    canonical_joint_pos = picked["joint_pos_canonical"]
    canonical_joint_vel = picked["joint_vel_canonical"]

    perm = _resolve_joint_perm_from_env(env, asset_cfg)
    # ``perm[k]`` is the articulation joint index for canonical column k
    # (IR-role order). We write ONLY these IR-mapped joints via
    # ``joint_ids=perm`` below — column k → joint perm[k]. Any extra
    # articulation joints a reference clip does NOT cover (e.g. a humanoid's
    # hands: G1 is 29 IR-mapped of 43 total) keep whatever the prior reset
    # event set. The previous code instead built a scatter buffer sized to
    # the CANONICAL joint count and wrote it with joint_ids=None, which
    # silently assumed num_joints == n_canonical — true for the 12-DoF
    # quadruped, but a (n, 29)→(n, 43) shape-mismatch crash on a humanoid.
    asset_joint_pos = canonical_joint_pos
    asset_joint_vel = canonical_joint_vel

    if joint_noise > 0.0:
        asset_joint_pos = asset_joint_pos + _torch.randn_like(asset_joint_pos) * float(joint_noise)

    # Pool storage (ours, wxyz) -> canonical xyzw; il_compat.write_root_pose converts canonical to the sim's order.
    root_quat_xyzw = root_quat_wxyz[:, [1, 2, 3, 0]]
    pose7 = _torch.cat([root_pos, root_quat_xyzw], dim=-1)
    vel6 = _torch.cat([lin_vel, ang_vel], dim=-1)

    # `covered` is the second half of the subset and is NOT optional: an env
    # whose movement has no reference has no frame to be started on, so it
    # keeps whatever the prior reset events set. Folding it into the same mask
    # keeps the "subset BEFORE the write" property the note above relies on.
    mask = covered
    if rsi_prob < 1.0:
        mask = mask & (_torch.rand(n, device=torch_device(env.device))
                       < float(rsi_prob))
    if bool(mask.all()):
        env_ids_write = env_ids_long
    else:
        if not bool(mask.any()):
            return
        env_ids_write = env_ids_long[mask]
        pose7 = pose7[mask]
        vel6 = vel6[mask]
        asset_joint_pos = asset_joint_pos[mask]
        asset_joint_vel = asset_joint_vel[mask]

    # Defensive clamp + nan-sanitize before writing to the sim. The pool
    # builder already filters obvious garbage, but joint_noise can push a
    # borderline pose out of range, and future pool sources may not be
    # pre-filtered. A single NaN root_pos written here propagates to every
    # physics read thereafter and is the hardest failure mode to recover
    # from — cheap to guard, expensive to debug.
    pose7 = _torch.nan_to_num(pose7, nan=0.0, posinf=0.0, neginf=0.0)
    pose7[:, 2].clamp_(min=0.15, max=1.5)  # root z must be above contact radius
    vel6 = _torch.nan_to_num(vel6, nan=0.0, posinf=0.0, neginf=0.0)
    vel6[:, 0:3].clamp_(-10.0, 10.0)  # lin_vel
    vel6[:, 3:6].clamp_(-20.0, 20.0)  # ang_vel
    asset_joint_pos = _torch.nan_to_num(
        asset_joint_pos, nan=0.0, posinf=0.0, neginf=0.0
    )
    asset_joint_vel = _torch.nan_to_num(
        asset_joint_vel, nan=0.0, posinf=0.0, neginf=0.0
    ).clamp_(-30.0, 30.0)

    il_compat.write_root_pose(asset, pose7, env_ids=env_ids_write)
    il_compat.write_root_velocity(asset, vel6, env_ids=env_ids_write)
    # joint_ids=perm: write each canonical column to its IR-mapped articulation
    # joint, leaving uncovered joints (humanoid hands) untouched. For the
    # quadruped perm covers all joints, so this is identical to the prior
    # write-all behaviour there.
    asset.write_joint_state_to_sim(
        asset_joint_pos, asset_joint_vel, joint_ids=perm, env_ids=env_ids_write
    )
