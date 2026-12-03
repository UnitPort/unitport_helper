# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0
"""Reference clips for the tracking runtimes: launch inputs, loading, digest checks, resampling and body replay.

One implementation read by Mimic (``task_mimic.py``, DeepMimic) and BeyondMimic (``task_tracking.py``):

* the launch delivers each compiled clip through the motion channel; a clip is loaded with its registered loader
  only after its format and content digest match what the compiler froze;
* a clip is resampled to the control period (linear joints and root position, slerp root rotation), its robot
  joints mapped by the compiler-frozen address map, the others held at the idle pose, and its start moved to the
  env origin in x / y;
* a clip a Motion loops ends where it starts: a seam that does not meet is eased closed (``close_loop``);
* body poses come from the engine itself: every frame's state is written and the bodies read back (one
  forward-kinematics implementation);
* every joint row a policy observes is in the policy's action order (``policy_joint_order``), and a reference row
  measured before the first reset is zeros of its width (``measuring``).

The robot family takes no part (robot_readiness_design.md IRA-17/20): the loaders' contract still carries a
family argument, filled with a fixed tag nothing reads (new_training_design.md §11.16 group F).
Quaternions are (x, y, z, w) throughout; ``il_compat`` converts at every simulator read and write.
"""

from __future__ import annotations

import math

from application.training.isaac_lab import il_compat as _ilc

#: The family argument the motion loaders' contract requires; no loader or consumer reads it (§11.16 group F).
LOADER_FAMILY_TAG = 'untagged'


def number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def t(value):
    """The Torch view of a simulator buffer (Newton ProxyArray or a tensor)."""
    import torch
    if isinstance(value, torch.Tensor):
        return value
    view = getattr(value, 'torch', None)
    if isinstance(view, torch.Tensor):
        return view
    raise ValueError('Simulator data has no supported Torch tensor view')


# ------------------------------------------------------------------ torch quaternion helpers (x, y, z, w)
def quat_mul(a, b):
    import torch
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack((aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz), dim=-1)


def quat_conj(q):
    import torch
    return torch.cat((-q[..., :3], q[..., 3:4]), dim=-1)


def quat_rotate(q, v):
    import torch
    xyz, w = q[..., :3], q[..., 3:4]
    t_ = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t_ + torch.cross(xyz, t_, dim=-1)


def quat_rotate_inverse(q, v):
    """``v`` expressed in the frame ``q`` rotates into the world."""
    return quat_rotate(quat_conj(q), v)


def quat_angle(q):
    """Rotation angle (rad, in [0, pi]) of each unit quaternion."""
    import torch
    return 2.0 * torch.atan2(torch.linalg.norm(q[..., :3], dim=-1), torch.abs(q[..., 3]))


def heading_quat(q):
    """The yaw-only part of each quaternion."""
    import torch
    x, y, z, w = q.unbind(-1)
    yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    zero = torch.zeros_like(yaw)
    return torch.stack((zero, zero, torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)), dim=-1)


def quat_from_euler_xyz(roll, pitch, yaw):
    """The rotation yaw (z) after pitch (y) after roll (x), each about the fixed world axes."""
    import torch
    cr, sr = torch.cos(0.5 * roll), torch.sin(0.5 * roll)
    cp, sp = torch.cos(0.5 * pitch), torch.sin(0.5 * pitch)
    cy, sy = torch.cos(0.5 * yaw), torch.sin(0.5 * yaw)
    return torch.stack((cy * sr * cp - sy * cr * sp, cy * cr * sp + sy * sr * cp,
                        sy * cr * cp - cy * sr * sp, cy * cr * cp + sy * sr * sp), dim=-1)


def slerp(q0, q1, t_):
    import torch
    dot = (q0 * q1).sum(-1, keepdim=True)
    q1 = torch.where(dot < 0, -q1, q1)
    dot = torch.abs(dot).clamp(max=1.0)
    theta = torch.acos(dot)
    sin = torch.sin(theta)
    small = sin < 1e-6
    a = torch.where(small, 1.0 - t_, torch.sin((1.0 - t_) * theta) / torch.where(small, torch.ones_like(sin), sin))
    b = torch.where(small, t_, torch.sin(t_ * theta) / torch.where(small, torch.ones_like(sin), sin))
    out = a * q0 + b * q1
    return out / torch.linalg.norm(out, dim=-1, keepdim=True)


def angular_velocity(q0, q1, dt):
    """World-frame angular velocity taking q0 to q1 in dt."""
    import torch
    rel = quat_mul(q1, quat_conj(q0))
    rel = torch.where(rel[..., 3:4] < 0, -rel, rel)
    angle = quat_angle(rel)
    axis = rel[..., :3] / torch.linalg.norm(rel[..., :3], dim=-1, keepdim=True).clamp(min=1e-9)
    return axis * (angle / dt).unsqueeze(-1)


# ------------------------------------------------------------------ launch inputs
#: The launch's motion channel as the launcher parsed it; None until the launcher hands it over.
_LAUNCH = None


def _motion_channel(files, ranges, sku):
    return ([p.strip() for p in str(files or '').split(',') if p.strip()],
            [r.strip() for r in str(ranges).split(',')] if ranges else [], str(sku or ''))


def set_launch_motion_files(files, ranges, sku):
    """The launcher hands its parsed ``--unitport_amp_motion_files / _ranges / --unitport_robot_sku`` over before the
    env exists: it rewrites ``sys.argv`` to Hydra's leftovers first, so reading the command line later finds nothing
    (measured on the Spark 2026-10-24: 'expected 1 reference clip(s) from the launch, got 0')."""
    global _LAUNCH
    _LAUNCH = _motion_channel(files, ranges, sku)


#: The run's log directory as the launcher handed it over; None outside a training launch (tests, evaluation).
_RUN_DIR = None


def set_run_dir(path):
    """The launcher hands the run's log directory over before the env exists, next to the motion channel: a runtime
    writes the files that travel with the policy (Mimic's ``reference_timeline.npz``) there."""
    global _RUN_DIR
    _RUN_DIR = str(path) if path else None


def run_dir():
    return _RUN_DIR


def launch_motion_files():
    """(files, ranges, sku) the launch delivered: the one channel the agent fills (``{{MOTIONS}}``)."""
    if _LAUNCH is not None:
        return list(_LAUNCH[0]), list(_LAUNCH[1]), _LAUNCH[2]
    import argparse
    import sys
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--unitport_amp_motion_files', default='')
    parser.add_argument('--unitport_amp_motion_ranges', default='')
    parser.add_argument('--unitport_robot_sku', default='')
    args, _ = parser.parse_known_args(sys.argv[1:])
    return _motion_channel(args.unitport_amp_motion_files, args.unitport_amp_motion_ranges, args.unitport_robot_sku)


def sha256(path):
    import hashlib
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def clip_loader(row):
    """The registered loader for a compiled clip; a declared frame rate reaches loaders whose bytes carry none."""
    import inspect
    from application.training.motion.loaders import get_loader
    from application.training.motion.loaders.base import LOADER_REGISTRY
    kwargs = {}
    accepted = inspect.signature(LOADER_REGISTRY[row['format_id']].__init__).parameters
    fps = row.get('fps')
    if number(fps) and fps > 0 and 'fps' in accepted:
        kwargs['fps'] = float(fps)
    # A MotionPackage clip travels as its motion.npz alone; the compiler froze its manifest into the run.
    if row.get('manifest') is not None and 'manifest' in accepted:
        kwargs['manifest'] = row['manifest']
    return get_loader(row['format_id'], **kwargs)


def with_manifests(spec, manifests, label='Mimic'):
    """The compiled settings with each clip's frozen MotionPackage manifest (the start event carries them, in clip order;
    None for a clip that is not a package)."""
    if manifests is None:
        return spec
    if not isinstance(manifests, list) or len(manifests) != len(spec['clips']):
        raise ValueError(f'{label} needs one frozen manifest per clip')
    return dict(spec, clips=[dict(clip, manifest=manifest) for clip, manifest in zip(spec['clips'], manifests)])


def load_clip_file(row, path, sku, label='Mimic'):
    """One compiled clip's MotionClip from its delivered file, after its format and content digest match."""
    from pathlib import Path
    from application.training.motion.loaders import detect_motion_format
    fmt = detect_motion_format(path)
    if fmt != row['format_id']:
        raise ValueError(f"{label} clip {Path(path).name} is {fmt}, compiled as {row['format_id']}")
    if sha256(path) != row['sha256']:
        raise ValueError(f'{label} clip {Path(path).name} differs from the compiled clip (content digest)')
    if not sku:
        raise ValueError(f'{label} needs the robot identity the launch passes (--unitport_robot_sku)')
    clip = clip_loader(row).load(path, target_sku=sku, target_family=LOADER_FAMILY_TAG).clip
    if row.get('range') is not None:
        clip = clip.subrange(int(row['range'][0]), int(row['range'][1]))
    return clip


def load_clips(rows, joint_names, files=None, sku=None, check=None, label='Mimic'):
    """Each compiled clip as a MotionClip, checked against the launch files by count, format and content digest."""
    from pathlib import Path
    if files is None:
        files, _, sku = launch_motion_files()
    if len(files) != len(rows):
        raise ValueError(f"{label} expected {len(rows)} reference clip(s) from the launch, got {len(files)}")
    out = []
    for path, row, names in zip(files, rows, joint_names):
        clip = load_clip_file(row, path, sku, label)
        if check is not None:
            check(clip, Path(path).name)
        if clip.dof != len(names):
            raise ValueError(f"{label} clip {Path(path).name} has {clip.dof} joint columns, its address map {len(names)}")
        out.append(clip)
    return out


# ------------------------------------------------------------------ the policy's joint order and shape measuring
#: Where an env caches its policy joint order: one cache for every reference runtime in the env (the order is the
#: action term's, whichever Task category reads it).
JOINT_ORDER_ATTR = '_unitport_tracking_joint_order'


def policy_joint_order(env, asset_name, partial_code):
    """The asset's joint indices in the policy's action order, or None when that is the asset's own order.

    Every joint vector the policy sees (joint_pos, joint_vel, the reference rows, motor torques) is in this one order,
    the order the sealed interface declares for its action; a deployed consumer rebuilds the rows in it. A policy that
    leaves a joint of the tracked robot undriven is refused with the caller's issue code (``partial_code``)."""
    if hasattr(env, JOINT_ORDER_ATTR):
        return getattr(env, JOINT_ORDER_ATTR)
    import torch
    manager = getattr(env, 'action_manager', None)
    ids = None
    if manager is not None and 'joint_pos' in list(getattr(manager, 'active_terms', []) or []):
        ids = getattr(manager.get_term('joint_pos'), '_joint_ids', None)
    if isinstance(ids, slice) or ids is None:
        order = None
    else:
        ids = [int(i) for i in (ids.tolist() if hasattr(ids, 'tolist') else ids)]
        if sorted(ids) != list(range(int(t(env.scene[asset_name].data.joint_pos).shape[1]))):
            raise ValueError(partial_code + ': the policy must drive every joint of a tracked robot')
        order = None if ids == sorted(ids) else torch.tensor(ids, dtype=torch.long, device=env.device)
    setattr(env, JOINT_ORDER_ATTR, order)
    return order


def in_policy_order(env, x, asset_name, partial_code):
    """``x`` (envs x joints, asset order) with its columns in the policy's action order."""
    order = policy_joint_order(env, asset_name, partial_code)
    return x if order is None else x[:, order]


def measuring(env, state_attr, width, asset_name='robot'):
    """Zeros of an observation row's width while Isaac Lab's ObservationManager measures its terms, or None.

    The ObservationManager calls every term once to read its shape before the first reset, so before the start event
    built the runtime's reference (``env.<state_attr>``); nothing else reads the reference rows before then. A callable
    ``width`` receives the robot's joint count."""
    if getattr(env, state_attr, None) is not None:
        return None
    import torch
    if callable(width):
        width = width(int(t(env.scene[asset_name].data.joint_pos).shape[1]))
    return torch.zeros((int(env.num_envs), int(width)), device=env.device)


# ------------------------------------------------------------------ resampling and replay
def resample(clip, joint_ids, default_q, dt, device, label='Mimic'):
    """(root_pos, root_quat, joint_pos) of ``clip`` on the control period; starts at the origin in x / y."""
    import numpy as np
    import torch
    src_fps = float(clip.fps)
    n = int(clip.n_frames)
    duration = (n - 1) / src_fps
    count = int(math.floor(duration / dt + 1e-9)) + 1
    if count < 2:
        raise ValueError(f'{label} clip is shorter than two control steps')
    pos = torch.as_tensor(np.asarray(clip.root_pos, dtype=np.float32), device=device)
    quat = torch.as_tensor(np.asarray(clip.root_quat, dtype=np.float32), device=device)
    quat = quat / torch.linalg.norm(quat, dim=-1, keepdim=True)
    cols = torch.as_tensor(np.asarray(clip.joint_pos, dtype=np.float32), device=device)
    s = torch.arange(count, device=device, dtype=torch.float32) * dt * src_fps
    i0 = torch.clamp(torch.floor(s).long(), max=n - 1)
    i1 = torch.clamp(i0 + 1, max=n - 1)
    a = (s - i0.float()).unsqueeze(-1)
    root_pos = pos[i0] * (1 - a) + pos[i1] * a
    root_quat = slerp(quat[i0], quat[i1], a)
    joint = default_q.unsqueeze(0).repeat(count, 1)
    joint[:, joint_ids] = cols[i0] * (1 - a) + cols[i1] * a
    root_pos = root_pos - torch.tensor([float(root_pos[0, 0]), float(root_pos[0, 1]), 0.0], device=device)
    return root_pos, root_quat, joint


def forward_rates(root_pos, root_quat, joint, dt):
    """Forward differences on the control period; the last frame holds the rate before it."""
    import torch
    lin = torch.zeros_like(root_pos)
    ang = torch.zeros_like(root_pos)
    jvel = torch.zeros_like(joint)
    lin[:-1] = (root_pos[1:] - root_pos[:-1]) / dt
    ang[:-1] = angular_velocity(root_quat[:-1], root_quat[1:], dt)
    jvel[:-1] = (joint[1:] - joint[:-1]) / dt
    lin[-1], ang[-1], jvel[-1] = lin[-2], ang[-2], jvel[-2]
    return lin, ang, jvel


# ------------------------------------------------------------------ closing a loop's seam
#: How far a looping clip's last frame may sit from its first before the seam is closed: joint angle (rad), root tilt
#: (rad, the heading removed) and root height (m).
LOOP_JOINT_GAP, LOOP_ROOT_GAP, LOOP_HEIGHT_GAP = 0.25, 0.25, 0.05
#: The rates that size the closing blend (joint rad/s, root tilt rad/s, root height m/s) and its shortest length (s).
LOOP_CLOSE_RATES = (2.0, 1.5, 0.5)
LOOP_CLOSE_MIN_S = 0.3


def tilt_quat(q):
    """Each quaternion with its heading (yaw) removed."""
    return quat_mul(quat_conj(heading_quat(q)), q)


def loop_gaps(root_pos, root_quat, joint):
    """(joint rad, root tilt rad, root height m) between the last and the first frame of resampled frames."""
    import torch
    rel = quat_mul(tilt_quat(root_quat[-1]), quat_conj(tilt_quat(root_quat[0])))
    return (float(torch.max(torch.abs(joint[-1] - joint[0]))) if joint.numel() else 0.0, float(quat_angle(rel)),
            abs(float(root_pos[-1, 2]) - float(root_pos[0, 2])))


def close_loop(root_pos, root_quat, joint, dt, name, label='Mimic'):
    """A looping clip whose last frame does not meet its first is led back to it: over its last stretch the joints,
    the root tilt and the root height ease onto the first frame's (smoothstep; the heading and the x / y travel stay
    the clip's own, a loop cycle carries them). The stretch is as long as the largest gap needs at LOOP_CLOSE_RATES,
    at least LOOP_CLOSE_MIN_S and at most half the clip. Returns the frames, unchanged when the seam already meets."""
    import torch
    gaps = loop_gaps(root_pos, root_quat, joint)
    if gaps[0] <= LOOP_JOINT_GAP and gaps[1] <= LOOP_ROOT_GAP and gaps[2] <= LOOP_HEIGHT_GAP:
        return root_pos, root_quat, joint
    n = int(root_pos.shape[0])
    seconds = max(LOOP_CLOSE_MIN_S, *(g / r for g, r in zip(gaps, LOOP_CLOSE_RATES)))
    steps = max(1, min(int(math.ceil(seconds / dt)), (n - 1) // 2))
    u = torch.arange(1, steps + 1, device=root_pos.device, dtype=torch.float32) / steps
    w = (u * u * (3.0 - 2.0 * u)).unsqueeze(-1)
    root_pos, root_quat, joint = root_pos.clone(), root_quat.clone(), joint.clone()
    tail = slice(n - steps, n)
    joint[tail] = joint[tail] * (1 - w) + joint[0] * w
    root_pos[tail, 2] = root_pos[tail, 2] * (1 - w[:, 0]) + root_pos[0, 2] * w[:, 0]
    goal = quat_mul(heading_quat(root_quat[tail]), tilt_quat(root_quat[0]).expand(steps, 4))
    root_quat[tail] = slerp(root_quat[tail], goal, w)
    print(f'[UnitPort] {label} loop: {name}: the last frame sat {gaps[0]:.2f} rad in a joint, {gaps[1]:.2f} rad in root '
          f'tilt and {gaps[2]:.3f} m in root height from the first; the last {steps * dt:.2f} s are eased onto the '
          'first frame so the loop is continuous', flush=True)
    return root_pos, root_quat, joint


def replay_bodies(env, asset, root_pos, root_quat, joint, label='Mimic'):
    """Every frame's body poses (frames, bodies, ...), read back from the engine after writing that frame's state.

    Frames are written num_envs at a time, so this runs before any episode starts; positions are relative to the
    env origin the frame was written at."""
    import torch
    n_env = int(env.num_envs)
    device = root_pos.device
    total = root_pos.shape[0]
    origin = t(env.scene.env_origins)
    n_body = len(asset.body_names)
    body_pos = torch.zeros((total, n_body, 3), device=device)
    body_quat = torch.zeros((total, n_body, 4), device=device)
    for start in range(0, total, n_env):
        stop = min(total, start + n_env)
        ids = torch.arange(stop - start, device=device)
        pos = root_pos[start:stop] + origin[ids]
        _ilc.write_root_pose(asset, torch.cat((pos, root_quat[start:stop]), dim=-1), env_ids=ids)
        _ilc.write_root_velocity(asset, torch.zeros((stop - start, 6), device=device), env_ids=ids)
        asset.write_joint_state_to_sim(joint[start:stop], torch.zeros_like(joint[start:stop]), env_ids=ids)
        bodies = t(asset.data.body_pos_w)[ids]
        if not bool(torch.isfinite(bodies).all()) or not torch.allclose(bodies[:, 0], pos, atol=1e-3):
            raise ValueError(f'{label} could not read the engine body poses after writing a reference frame')
        body_pos[start:stop] = bodies - origin[ids].unsqueeze(1)
        body_quat[start:stop] = _ilc.body_quat_w(asset)[ids]
    return body_pos, body_quat


# ------------------------------------------------------------------ the floor: collision geometry against the ground
#: Directions the support points of a round or meshed collider are taken along (a Fibonacci sphere).
SUPPORT_DIRECTIONS = 96
#: Points on each rim of a cylinder.
RIM_POINTS = 32
#: A mesh with at most this many vertices keeps them all; a larger one keeps its support points.
MESH_POINTS_KEPT = 256
#: Height the start state is raised to above the ground when its lowest collision point is below it (m).
GROUND_FLOAT = 0.001
#: Width of the window a reference lift is spread over, each side of a frame (s).
LIFT_SPREAD_S = 0.1


def _fibonacci(count):
    golden = math.pi * (3.0 - math.sqrt(5.0))
    rows = []
    for i in range(count):
        z = 1.0 - 2.0 * (i + 0.5) / count
        r = math.sqrt(max(0.0, 1.0 - z * z))
        rows.append((r * math.cos(golden * i), r * math.sin(golden * i), z))
    return rows


def _axis_frame(axis):
    """(along, across_1, across_2) unit vectors of a USD ``axis`` token."""
    return {'X': ((1, 0, 0), (0, 1, 0), (0, 0, 1)), 'Y': ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
            'Z': ((0, 0, 1), (1, 0, 0), (0, 1, 0))}[str(axis or 'Z')]


def _shape_points(prim):
    """Points whose convex hull is the collider's own shape (round shapes to within 1 % of their radius), in the
    collider's frame; None for a shape this cannot place (it is then not measured)."""
    from pxr import Usd, UsdGeom
    kind = prim.GetTypeName()
    dirs = _fibonacci(SUPPORT_DIRECTIONS)

    def attr(name):
        value = prim.GetAttribute(name).Get()
        return None if value is None else float(value)

    if kind == 'Sphere':
        r = attr('radius')
        return None if r is None else [(r * x, r * y, r * z) for x, y, z in dirs]
    if kind in ('Capsule', 'Cylinder', 'Cone'):
        r, h = attr('radius'), attr('height')
        if r is None or h is None:
            return None
        along, a, b = _axis_frame(prim.GetAttribute('axis').Get())

        def at(s, u, v):
            """``s`` along the axis, ``u`` / ``v`` across it."""
            return tuple(s * along[i] + u * a[i] + v * b[i] for i in range(3))
        if kind == 'Capsule':
            return [tuple(e + r * d for e, d in zip(at(end * h / 2, 0, 0), row)) for end in (-1, 1) for row in dirs]
        ring = [(math.cos(2 * math.pi * k / RIM_POINTS), math.sin(2 * math.pi * k / RIM_POINTS)) for k in range(RIM_POINTS)]
        if kind == 'Cylinder':
            return [at(end * h / 2, r * c, r * s) for end in (-1, 1) for c, s in ring]
        return [at(-h / 2, r * c, r * s) for c, s in ring] + [at(h / 2, 0, 0)]
    if kind == 'Cube':
        s = attr('size')
        return None if s is None else [(x * s / 2, y * s / 2, z * s / 2) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    if kind == 'Mesh':
        points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
        if not points:
            return None
        import numpy as np
        rows = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(rows) > MESH_POINTS_KEPT:
            rows = rows[np.unique(np.argmax(rows @ np.asarray(dirs).T, axis=0))]
        return [tuple(float(v) for v in row) for row in rows]
    boundable = UsdGeom.Boundable(prim)
    if boundable:
        extent = UsdGeom.Boundable.ComputeExtentFromPlugins(boundable, Usd.TimeCode.Default())
        if extent and len(extent) == 2:
            lo, hi = extent
            return [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    return None


def collision_points_on_stage(root, body_names):
    """(points, body index of each point, names of the bodies measured): every enabled collider of each named rigid
    body under ``root``, in that body's frame. A collider belongs to the nearest rigid body above it."""
    from pxr import Usd, UsdGeom, UsdPhysics
    bodies = {}
    for prim in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
        if prim.HasAPI(UsdPhysics.RigidBodyAPI) and prim.GetName() not in bodies:
            bodies[prim.GetName()] = prim
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    points, owner, measured = [], [], []
    for index, name in enumerate(body_names):
        body = bodies.get(name)
        if body is None:
            continue
        found = False
        it = iter(Usd.PrimRange(body, Usd.TraverseInstanceProxies()))
        for prim in it:
            if prim == body:
                continue
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                it.PruneChildren()
                continue
            if not prim.HasAPI(UsdPhysics.CollisionAPI) or not prim.IsA(UsdGeom.Gprim):
                continue
            if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                continue
            local = _shape_points(prim)
            if not local:
                continue
            matrix = cache.ComputeRelativeTransform(prim, body)[0]
            for p in local:
                q = matrix.Transform((p[0], p[1], p[2]))
                points.append((float(q[0]), float(q[1]), float(q[2])))
                owner.append(index)
            found = True
        if found:
            measured.append(name)
    return points, owner, measured


def collision_points(env, asset):
    """The robot's collision geometry as points in its bodies' frames, read from the USD the engine loaded: the
    stage's first environment, else the asset file. None when no collider could be read (the floor is then not
    measured and the run says so)."""
    import re
    import torch
    names = list(asset.body_names)
    roots = []
    try:
        import isaaclab.sim as sim_utils
        stage = sim_utils.get_current_stage()
        path = re.sub(r'env_\.\*', 'env_0', str(asset.cfg.prim_path).replace('{ENV_REGEX_NS}', '/World/envs/env_0'))
        prim = stage.GetPrimAtPath(path) if stage is not None else None
        if prim is not None and prim.IsValid():
            roots.append(prim)
    except Exception:  # noqa: BLE001 - the asset file below is read instead
        pass
    usd_path = getattr(getattr(getattr(asset, 'cfg', None), 'spawn', None), 'usd_path', None)
    if isinstance(usd_path, str) and usd_path:
        try:
            from pxr import Usd
            opened = Usd.Stage.Open(usd_path, load=Usd.Stage.LoadAll)
            if opened is not None and opened.GetDefaultPrim():
                roots.append(opened.GetDefaultPrim())
        except Exception:  # noqa: BLE001 - nothing to read from
            pass
    for root in roots:
        points, owner, _ = collision_points_on_stage(root, names)
        if points:
            device = env.device
            return (torch.tensor(points, dtype=torch.float32, device=device),
                    torch.tensor(owner, dtype=torch.long, device=device))
    return None


def lowest_point(geometry, body_pos, body_quat, chunk=1024):
    """World height of the lowest collision point of each pose; ``body_pos`` / ``body_quat`` are (N, bodies, ...)."""
    import torch
    points, owner = geometry
    out = []
    for start in range(0, int(body_pos.shape[0]), chunk):
        pos = body_pos[start:start + chunk][:, owner]
        quat = body_quat[start:start + chunk][:, owner]
        world_z = quat_rotate(quat, points.unsqueeze(0).expand(pos.shape[0], -1, -1))[..., 2] + pos[..., 2]
        out.append(world_z.min(dim=1).values)
    return torch.cat(out) if out else torch.zeros(0, device=body_pos.device)


def spread_lift(deficit, width):
    """A lift at least ``deficit`` at every frame, spread over ``width`` frames each side so it rises and falls smoothly
    (a running maximum, then a running mean of it)."""
    import torch
    if width <= 0 or int(deficit.numel()) < 2:
        return deficit.clone()
    pad = deficit.view(1, 1, -1)
    peak = torch.nn.functional.max_pool1d(torch.nn.functional.pad(pad, (width, width), mode='replicate'),
                                          2 * width + 1, stride=1)
    mean = torch.nn.functional.avg_pool1d(torch.nn.functional.pad(peak, (width, width), mode='replicate'),
                                          2 * width + 1, stride=1)
    return torch.maximum(mean.view(-1), deficit)
