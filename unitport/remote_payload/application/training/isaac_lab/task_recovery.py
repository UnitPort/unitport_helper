# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0
"""Recovery (get up): fallen starts, the shared success tracker, and its rewards.

One implementation read by the reset event, the four Recovery rewards and the
evaluator (new_task_design.md §R.10). Starts are drawn per episode:

* ``static``  - lying: tilted by an angle drawn from ``static.tilt_deg`` towards an azimuth
  drawn from ``azimuth`` (relative to the body heading; 0 tips it forward), joints drawn ``joint_scale`` of the way from the default pose
  to each soft limit (only the joints a reset may move), resting just above the ground;
* ``dynamic`` - falling: released at stand height plus ``dynamic.drop_m`` with a
  tilt drawn from ``dynamic.tilt_deg``;
* ``stand``   - a fixed share starts upright in the default (Idle) pose so the
  policy also learns to stay standing.

Two training aids, both off in evaluation: ``ease_steps`` grows the drawn tilt, drop
and joint spread from a tenth of their settings to the full settings over that many
environment steps; ``assist_share`` pulls the topmost body up by that share of the
robot's weight, fading with height and gone after ``assist_steps``.

Success is "upright and the base inside the stand-height band, held for
``hold_s``"; it counts as on time when reached within ``rise_s`` of the reset.

Recovery is state-triggered (new_task_design.md §R.10.8): ``recovering`` is its phase. It is on from a
lying or falling start, off once the body has stood in the band for ``hold_s``, and on again when a
recovered body falls (``FALLEN_TILT`` or below half the band). The owner command reads it through
``recovering(env)``: Recovery's rewards count while it is on, the commanded Steering item's otherwise.

``ground`` says where height zero is: ``flat`` is the plane ``ground_z`` above each env
origin; ``terrain`` is the collision surface under ``/World/ground`` (generated rough
terrain or a scene), found by a ray cast straight down under each point that is placed
or measured.
"""

from __future__ import annotations

import math

from application.training.isaac_lab import il_compat as _ilc

START_KINDS = ('static', 'dynamic', 'stand', 'other')  # 'other': an env another Task category owns this episode
#: Tilt (rad) at or below which the body counts as upright for success.
UPRIGHT_TILT = math.radians(20.0)
#: Tilt (rad) beyond which a recovered body counts as fallen again.
FALLEN_TILT = math.radians(60.0)
#: Clearance (m) between the lowest body origin (at the drawn joints) and the ground for a lying start.
LYING_CLEARANCE = 0.08
#: Share of the full start difficulty an eased-in run begins with.
EASE_FLOOR = 0.1
#: Steps between two training telemetry lines of the on-time success rates.
REPORT_EVERY = 240
#: Where height zero is (see the module docstring).
GROUND_KINDS = ('flat', 'terrain')
#: The terrain prim every compiled scene spawns its ground under.
GROUND_PRIM = '/World/ground'
#: Horizontal offsets, as shares of the standing height, of the points whose mean terrain height is the base's ground.
FOOTPRINT = ((0.0, 0.0), (0.25, 0.0), (-0.25, 0.0), (0.0, 0.25), (0.0, -0.25))


def _t(value):
    """The Torch view of a simulator buffer (Newton ProxyArray or a tensor)."""
    import torch
    if isinstance(value, torch.Tensor):
        return value
    view = getattr(value, 'torch', None)
    if isinstance(view, torch.Tensor):
        return view
    raise ValueError('Simulator data has no supported Torch tensor view')


def validate_spec(spec):
    """The resolved Recovery settings the compiler embeds; raises on anything malformed."""
    def pair(value, lo, hi):
        return (isinstance(value, (list, tuple)) and len(value) == 2
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value)
                and lo <= value[0] <= value[1] <= hi)
    keys = {'starts', 'azimuth', 'static_tilt', 'dynamic_tilt', 'dynamic_drop', 'stand_share', 'rise_s', 'hold_s',
            'ease_steps', 'assist_share', 'assist_steps', 'band', 'stand_height', 'ground_z', 'ground'}
    if not isinstance(spec, dict) or set(spec) != keys:
        raise ValueError('Recovery settings have an unknown shape')
    if spec['ground'] not in GROUND_KINDS:
        raise ValueError('Recovery ground must be one of: ' + ', '.join(GROUND_KINDS))
    if not spec['starts'] or set(spec['starts']) - {'static', 'dynamic'} or len(set(spec['starts'])) != len(spec['starts']):
        raise ValueError('Recovery needs at least one start: static or dynamic')
    if not pair(spec['azimuth'], -math.pi - 1e-9, math.pi + 1e-9):
        raise ValueError('Recovery tilt azimuth must lie within -pi and pi')
    if not pair(spec['static_tilt'], 0.0, math.pi) or not pair(spec['dynamic_tilt'], 0.0, math.pi):
        raise ValueError('Recovery tilt ranges must lie within 0 and pi')
    if not pair(spec['dynamic_drop'], 0.0, 5.0):
        raise ValueError('Recovery drop heights must lie within 0 and 5 m')
    if not pair(spec['band'], 1e-6, 10.0):
        raise ValueError('Recovery needs the robot stand-height band')
    for key in ('ease_steps', 'assist_steps'):
        if isinstance(spec[key], bool) or not isinstance(spec[key], int) or spec[key] < 0:
            raise ValueError('Recovery setting out of range: ' + key)
    for key, lo, hi in (('stand_share', 0.0, 0.9), ('assist_share', 0.0, 1.0), ('rise_s', 0.1, 60.0), ('hold_s', 0.01, 60.0),
                        ('stand_height', 1e-6, 10.0), ('ground_z', -100.0, 100.0)):
        value = spec[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not lo <= value <= hi:
            raise ValueError('Recovery setting out of range: ' + key)
    return spec


class RecoveryState:
    """Per-env episode state shared by the rewards, the reset event and the evaluator."""

    def __init__(self, env, spec):
        import torch
        n, device = env.num_envs, env.device
        self.spec = spec
        self.kind = torch.full((n,), START_KINDS.index('stand'), dtype=torch.long, device=device)
        self.hold = torch.zeros(n, device=device)
        self.success = torch.zeros(n, dtype=torch.bool, device=device)
        self.success_t = torch.full((n,), float('nan'), device=device)
        self.refell = torch.zeros(n, dtype=torch.bool, device=device)
        self.recovering = torch.zeros(n, dtype=torch.bool, device=device)
        self.prev_up = torch.full((n,), float('nan'), device=device)
        self.prev_h = torch.full((n,), float('nan'), device=device)
        self.bounty = torch.zeros(n, device=device)
        self.step = -1
        self.offsets = None
        self.finished = torch.zeros(len(START_KINDS), device=device)
        self.recovered = torch.zeros(len(START_KINDS), device=device)
        self.reported_at = 0
        self.floor_step, self.floor_z = None, None

    def floor(self, env, asset_name='robot'):
        """World z of the ground under each env's base (cached for the step)."""
        import torch
        step = int(getattr(env, 'common_step_counter', 0))
        if self.floor_step == step and self.floor_z is not None:
            return self.floor_z
        origins = _t(env.scene.env_origins)
        if self.spec['ground'] == 'flat':
            floor = origins[:, 2] + float(self.spec['ground_z'])
        else:
            root = _t(env.scene[asset_name].data.root_pos_w)
            ring = torch.tensor(FOOTPRINT, dtype=root.dtype, device=root.device) * float(self.spec['stand_height'])
            ids = torch.arange(env.num_envs, device=root.device)
            floor = ground_under(env, self.spec, ids, root[:, None, :2] + ring[None], root[:, 2]).mean(dim=1)
        self.floor_step, self.floor_z = step, floor
        return floor

    def measure(self, env, asset_name='robot'):
        """(cos tilt, base height above the ground) for every env."""
        import torch
        data = env.scene[asset_name].data
        up = torch.clamp(-_t(data.projected_gravity_b)[:, 2], -1.0, 1.0)
        height = _t(data.root_pos_w)[:, 2] - self.floor(env, asset_name)
        return up, height

    def update(self, env, asset_name='robot'):
        """Advance the tracker once per environment step (idempotent within a step)."""
        import torch
        step = int(getattr(env, 'common_step_counter', 0))
        if step == self.step:
            return
        self.step = step
        dt = float(env.step_dt)
        up, height = self.measure(env, asset_name)
        lo, hi = float(self.spec['band'][0]), float(self.spec['band'][1])
        standing = (up >= math.cos(UPRIGHT_TILT)) & (height >= lo) & (height <= hi)
        self.hold = torch.where(standing, self.hold + dt, torch.zeros_like(self.hold))
        elapsed = _t(env.episode_length_buf).to(self.hold.dtype) * dt
        counted = self.kind < START_KINDS.index('stand')
        fresh = counted & ~self.success & (self.hold >= float(self.spec['hold_s']))
        self.success |= fresh
        self.success_t = torch.where(fresh, elapsed, self.success_t)
        late = torch.clamp(elapsed - float(self.spec['rise_s']), min=0.0)
        scale = torch.exp(-late / float(self.spec['rise_s']))
        self.bounty = torch.where(fresh, scale / dt, torch.zeros_like(self.bounty))
        fallen = (up < math.cos(FALLEN_TILT)) | (height < 0.5 * lo)
        self.refell |= self.success & fallen
        regained = self.recovering & (self.hold >= float(self.spec['hold_s']))
        mine = self.kind != START_KINDS.index('other')
        self.recovering = (self.recovering & ~regained) | (~self.recovering & fallen & mine)
        self.up, self.height = up, height

    def progress(self, which):
        """Potential change since the previous step, per second; zero right after a reset."""
        import torch
        now = self.up if which == 'up' else torch.clamp(self.height, max=float(self.spec['band'][0]))
        prev = self.prev_up if which == 'up' else self.prev_h
        delta = torch.where(torch.isnan(prev), torch.zeros_like(now), now - prev)
        if which == 'up':
            self.prev_up = now.clone()
        else:
            self.prev_h = now.clone()
        return delta

    def tally(self, env, env_ids, item):
        """Count the episodes ending now, by start type, and print their on-time rate now and then."""
        import torch
        if getattr(env, '_unitport_eval', False) or int(getattr(env, 'common_step_counter', 0)) == 0:
            return
        kind = self.kind[env_ids]
        on_time = (self.success & (self.success_t <= float(self.spec['rise_s']) + 1e-6))[env_ids].float()
        self.finished.index_add_(0, kind, torch.ones_like(on_time))
        self.recovered.index_add_(0, kind, on_time)
        step = int(env.common_step_counter)
        if step - self.reported_at < REPORT_EVERY:
            return
        self.reported_at = step
        parts = []
        for index, name in enumerate(START_KINDS):
            if name in ('static', 'dynamic') and float(self.finished[index]) > 0:
                parts.append(f'{item}.{name}=' + format(float(self.recovered[index] / self.finished[index]), '.5f'))
        self.finished.zero_()
        self.recovered.zero_()
        if parts:
            print('[UnitPort][CMDMETRICS] ' + ' '.join(parts), flush=True)

    def start(self, env_ids, kinds):
        self.kind[env_ids] = kinds
        self.hold[env_ids] = 0.0
        self.success[env_ids] = False
        self.success_t[env_ids] = float('nan')
        self.refell[env_ids] = False
        self.recovering[env_ids] = self.kind[env_ids] < START_KINDS.index('stand')
        self.prev_up[env_ids] = float('nan')
        self.prev_h[env_ids] = float('nan')
        self.bounty[env_ids] = 0.0
        self.floor_step = None


def state(env, spec=None):
    """The env's one RecoveryState; the reset event creates it with the compiled settings."""
    tracker = getattr(env, '_unitport_recovery', None)
    if tracker is None:
        if spec is None:
            raise ValueError('Recovery state requested before its reset event ran')
        tracker = RecoveryState(env, validate_spec(spec))
        env._unitport_recovery = tracker
    return tracker


class TerrainGround:
    """The collision surface under ``GROUND_PRIM`` as one Warp mesh, ray-cast straight down.

    Read once from the stage the way Isaac Lab's ray caster reads its mesh: every Mesh prim
    (instance proxies included) with a collision API, or every Mesh when none has one, in
    world coordinates, polygons fanned into triangles; a Plane prim becomes a 2e6 m square
    at its height."""

    def __init__(self, points, triangles, device):
        from isaaclab.utils.warp import convert_to_warp_mesh
        self.mesh = convert_to_warp_mesh(points, triangles, device=str(device))

    @classmethod
    def from_stage(cls, env, root=GROUND_PRIM):
        import numpy as np
        from pxr import Usd, UsdGeom, UsdPhysics
        import isaaclab.sim as sim_utils
        top = sim_utils.get_current_stage().GetPrimAtPath(root)
        if not top.IsValid():
            raise RuntimeError('Recovery found no ground prim at ' + root)
        meshes, planes = [], []
        for prim in Usd.PrimRange(top, Usd.TraverseInstanceProxies()):
            if not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Plane)):
                continue
            world = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
            if prim.IsA(UsdGeom.Plane):
                planes.append(world[3, :3])
                continue
            mesh = UsdGeom.Mesh(prim)
            points, indices, counts = (mesh.GetPointsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get(),
                                       mesh.GetFaceVertexCountsAttr().Get())
            if not points or not indices or not counts:
                continue
            meshes.append((prim.HasAPI(UsdPhysics.CollisionAPI),
                           np.asarray(points, dtype=np.float64) @ world[:3, :3] + world[3, :3],
                           np.asarray(indices, dtype=np.int64), np.asarray(counts, dtype=np.int64)))
        if any(m[0] for m in meshes):
            meshes = [m for m in meshes if m[0]]
        all_points, all_tris, base = [], [], 0
        for _, points, indices, counts in meshes:
            starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
            fan = [np.stack((np.full(c - 2, s), s + np.arange(1, c - 1), s + np.arange(2, c)), axis=1)
                   for s, c in zip(starts, counts) if c >= 3]
            if not fan:
                continue
            all_tris.append(indices[np.concatenate(fan)] + base)
            all_points.append(points)
            base += len(points)
        for x, y, z in planes:
            all_points.append(np.array([[x - 1e6, y - 1e6, z], [x + 1e6, y - 1e6, z], [x + 1e6, y + 1e6, z], [x - 1e6, y + 1e6, z]]))
            all_tris.append(np.array([[0, 1, 2], [0, 2, 3]]) + base)
            base += 4
        if not all_tris:
            raise RuntimeError('Recovery found no ground surface under ' + root)
        ground = cls(np.concatenate(all_points), np.concatenate(all_tris), env.device)
        print(f'[UnitPort] Recovery ground: {base} vertices, {sum(len(t) for t in all_tris)} triangles under {root}', flush=True)
        return ground

    def height(self, xy, top):
        """World z of the first surface straight below (x, y, top); NaN where there is none."""
        import torch
        from isaaclab.utils.warp import raycast_mesh
        starts = torch.cat((xy, top.unsqueeze(-1)), dim=-1).float().contiguous()
        down = torch.zeros_like(starts)
        down[:, 2] = -1.0
        hits = raycast_mesh(starts, down, self.mesh)[0][:, 2]
        return torch.where(torch.isfinite(hits), hits, torch.full_like(hits, float('nan')))


def ground_under(env, spec, ids, xy, above=None):
    """World z of the ground under the points ``xy`` (shape (len(ids), ..., 2)) of envs ``ids``.

    A ray starts twice the standing height plus a metre above the env origin, or above ``above``
    (per env) when that is higher; where it finds nothing the env origin's height is used."""
    import torch
    shape = xy.shape[:-1]
    origin = _t(env.scene.env_origins)[ids, 2].to(xy.dtype).reshape((-1,) + (1,) * (len(shape) - 1))
    if spec['ground'] == 'flat':
        return (origin + float(spec['ground_z'])).expand(shape)
    ground = getattr(env, '_unitport_ground', None)
    if ground is None:
        ground = env._unitport_ground = TerrainGround.from_stage(env)
    top = origin if above is None else torch.maximum(origin, above.to(xy.dtype).reshape(origin.shape))
    top = (top + 2.0 * float(spec['stand_height']) + 1.0).expand(shape)
    z = ground.height(xy.reshape(-1, 2), top.reshape(-1)).to(xy.dtype).reshape(shape)
    return torch.where(torch.isnan(z), origin.expand(shape), z)


def _random_axis_quat(angle, device, azimuth=(-math.pi, math.pi)):
    """Quaternions (x, y, z, w): a random yaw, then a tilt by ``angle`` towards an azimuth drawn from ``azimuth``.

    The azimuth is measured from that heading, counter-clockwise seen from above: 0 tips the top forward,
    pi/2 to the left. Tilting about a horizontal axis at azimuth + pi/2 moves the top towards the azimuth."""
    import torch
    n = angle.shape[0]
    lo, hi = float(azimuth[0]), float(azimuth[1])
    yaw = torch.rand(n, device=device) * 2.0 * math.pi
    azimuth = yaw + 0.5 * math.pi + lo + torch.rand(n, device=device) * (hi - lo)
    half = 0.5 * angle
    tilt = torch.stack((torch.cos(azimuth) * torch.sin(half), torch.sin(azimuth) * torch.sin(half),
                        torch.zeros_like(half), torch.cos(half)), dim=-1)
    turn = torch.stack((torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(0.5 * yaw), torch.cos(0.5 * yaw)), dim=-1)
    return _quat_mul(tilt, turn)


def _quat_mul(a, b):
    import torch
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack((aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz), dim=-1)


def _quat_rotate(q, v):
    import torch
    xyz, w = q[..., :3], q[..., 3:4]
    t = 2.0 * torch.cross(xyz, v, dim=-1)
    return v + w * t + torch.cross(xyz, t, dim=-1)


def _body_offsets(env, asset):
    """Body origins relative to the root, in the root frame, at the first reset (the default pose)."""
    import torch
    data = asset.data
    root = _t(data.root_pos_w)[0]
    quat = _ilc.root_quat_w(asset)[0]
    rel = _t(data.body_pos_w)[0] - root
    inverse = torch.cat((-quat[:3], quat[3:]))
    offsets = _quat_rotate(inverse.expand(rel.shape[0], 4), rel)
    if not torch.isfinite(offsets).all():
        raise ValueError('Recovery could not read the robot body positions')
    return offsets


def _owner_command(env):
    """The velocity command when one policy trains several Task categories, else None."""
    try:
        command = env.command_manager.get_term('base_velocity')
    except Exception:
        return None
    return command if getattr(command, '_owner', None) is not None else None


def owner_mask(env, ids, item):
    """Which of ``ids`` ``item`` owns this episode when one policy trains several Task categories (None: all)."""
    command = _owner_command(env)
    if command is None:
        return None
    claimed = command._rsi_item[ids]
    if command._forced_owner is not None:
        drawn = command._forced_owner[ids]
        command._rsi_item[ids] = drawn
        command._rsi_stamp[ids] = int(getattr(env, 'common_step_counter', 0) or 0)
    else:
        drawn = claimed if bool((claimed >= 0).all()) else command.claim_items(ids)
    return drawn == list(command.item_ids).index(item)


def reset_fallen(env, env_ids, spec, joint_scale=0.5, noise_joints=None, item='recover', asset_name='robot'):
    """Draw each episode's start (stand / lying / falling) and write it to the simulator."""
    import torch
    tracker = state(env, spec)
    asset = env.scene[asset_name]
    if tracker.offsets is None:
        tracker.offsets = _body_offsets(env, asset)
    ids = _ilc.env_ids_tensor(env_ids, env.num_envs, env.device)
    if int(ids.numel()) == 0:
        return
    mine = owner_mask(env, ids, item)
    if mine is not None:
        # Several Task categories: only the envs Recovery owns this episode start fallen.
        tracker.tally(env, ids[~mine], item)
        tracker.start(ids[~mine], torch.full_like(ids[~mine], START_KINDS.index('other')))
        ids = ids[mine]
    n = int(ids.numel())
    if n == 0:
        return
    starts = torch.tensor([START_KINDS.index(kind) for kind in spec['starts']], device=env.device)
    if getattr(env, '_unitport_eval', False):
        # Evaluation: every episode starts fallen, the selected start types split evenly by env index.
        kinds = starts[ids % len(starts)]
    else:
        pick = starts[torch.randint(len(starts), (n,), device=env.device)]
        kinds = torch.where(torch.rand(n, device=env.device) < float(spec['stand_share']),
                            torch.full_like(pick, START_KINDS.index('stand')), pick)
    tracker.tally(env, ids, item)
    tracker.start(ids, kinds)
    fallen = kinds != START_KINDS.index('stand')
    if not bool(fallen.any()):
        return
    sel = ids[fallen]
    kind = kinds[fallen]
    m = int(sel.numel())
    static = kind == START_KINDS.index('static')

    def draw(pair):
        lo, hi = float(pair[0]), float(pair[1])
        return lo + torch.rand(m, device=env.device) * (hi - lo)

    ease = difficulty(env, spec)
    angle = torch.where(static, draw(spec['static_tilt']), draw(spec['dynamic_tilt'])) * ease
    default_root = _ilc.default_root_state(asset)[sel]
    quat = _quat_mul(_random_axis_quat(angle, env.device, spec['azimuth']), default_root[:, 3:7])
    offsets = tracker.offsets.unsqueeze(0).expand(m, -1, -1)
    rotated = _quat_rotate(quat.unsqueeze(1).expand(-1, offsets.shape[1], -1), offsets)
    xy = _t(env.scene.env_origins)[sel, :2] + default_root[:, :2]
    rest = (ground_under(env, spec, sel, xy[:, None, :] + rotated[..., :2]) - rotated[..., 2]).max(dim=1).values + LYING_CLEARANCE
    floor = ground_under(env, spec, sel, xy[:, None, :])[:, 0]
    fall = torch.maximum(floor + float(spec['stand_height']) + draw(spec['dynamic_drop']) * ease, rest)
    pos = torch.cat((xy, torch.where(static, rest, fall).unsqueeze(-1)), dim=-1)
    _ilc.write_root_pose(asset, torch.cat((pos, quat), dim=-1), env_ids=sel)
    _ilc.write_root_velocity(asset, torch.zeros((m, 6), device=env.device), env_ids=sel)
    default = _t(asset.data.default_joint_pos)[sel].clone()
    limits = _t(asset.data.soft_joint_pos_limits)[sel]
    lo = torch.where(torch.isfinite(limits[..., 0]), limits[..., 0], default - math.pi)
    hi = torch.where(torch.isfinite(limits[..., 1]), limits[..., 1], default + math.pi)
    default = torch.minimum(torch.maximum(default, lo), hi)
    a = default + float(joint_scale) * ease * (lo - default)
    b = default + float(joint_scale) * ease * (hi - default)
    drawn = a + torch.rand_like(default) * (b - a)
    joints = default
    if noise_joints is None:
        joints = drawn
    elif noise_joints:
        moved = asset.find_joints(list(noise_joints), preserve_order=True)[0]
        joints[:, moved] = drawn[:, moved]
    asset.write_joint_state_to_sim(joints, torch.zeros_like(joints), env_ids=sel)
    _place_by_kinematics(env, spec, asset, sel, pos, quat, static)


def difficulty(env, spec):
    """Share of the configured start difficulty this reset draws: 1 unless an ease-in is still running."""
    steps = int(spec['ease_steps'])
    if not steps or getattr(env, '_unitport_eval', False):
        return 1.0
    done = min(1.0, float(getattr(env, 'common_step_counter', 0) or 0) / steps)
    return EASE_FLOOR + (1.0 - EASE_FLOOR) * done


def assist_lift(env, spec, item='recover', asset_name='robot'):
    """Pull lying and falling envs up at the topmost body (of the default pose), world-vertical.

    The pull is ``assist_share`` of the robot's weight, times ``1 - sin(pi/2 * height / standing)``
    (HumanUP's drag-force fade) and ``1 - step / assist_steps``. Standing starts, other Task
    categories and evaluation get none; once the assist has run out it is zeroed and stays off.
    """
    import torch
    tracker = getattr(env, '_unitport_recovery', None)
    if tracker is None or tracker.offsets is None or getattr(tracker, 'assist_off', False):
        return
    asset = env.scene[asset_name]
    if getattr(tracker, 'assist_body', None) is None:
        tracker.assist_body = int(torch.argmax(tracker.offsets[:, 2]).item())
        data = asset.data
        mass = getattr(data, 'default_mass', None)
        mass = _ilc.body_masses(asset) if mass is None else mass
        gravity = getattr(getattr(getattr(env, 'sim', None), 'cfg', None), 'gravity', None)
        g = abs(float(gravity[2])) if gravity is not None else 9.81
        tracker.assist_weight = _t(mass).to(env.device).reshape(env.num_envs, -1).sum(dim=1) * g
        print(f'[UnitPort] Recovery assist ({item}): up to {float(spec["assist_share"]):.0%} of '
              f'{float(tracker.assist_weight[0]):.1f} N on body {tracker.assist_body}, '
              f'gone after {int(spec["assist_steps"])} steps', flush=True)
    step = float(getattr(env, 'common_step_counter', 0) or 0)
    left = 0.0 if getattr(env, '_unitport_eval', False) else max(0.0, 1.0 - step / float(spec['assist_steps']))
    n = env.num_envs
    forces = torch.zeros((n, 1, 3), device=env.device)
    if left > 0.0:
        _, height = tracker.measure(env, asset_name)
        level = torch.clamp(height / float(spec['stand_height']), 0.0, 1.0)
        fallen = tracker.kind < START_KINDS.index('stand')
        forces[:, 0, 2] = (float(spec['assist_share']) * left * tracker.assist_weight
                           * (1.0 - torch.sin(0.5 * math.pi * level)) * fallen)
    _ilc.set_forces_and_torques(asset, forces, torch.zeros_like(forces),
                                body_ids=torch.tensor([tracker.assist_body], device=env.device),
                                env_ids=None, is_global=True)
    if left <= 0.0 and not getattr(env, '_unitport_eval', False):
        tracker.assist_off = True


def _place_by_kinematics(env, spec, asset, ids, pos, quat, static):
    """Re-place the root from the body poses the engine computed for the drawn joints.

    The rest height above came from the default pose; drawn joints move the limbs, so
    a lying start rests its lowest body origin ``LYING_CLEARANCE`` above the ground and
    a falling start is only ever raised. Newton recomputes body poses on the first read
    after a joint write; a stale read (root body not where the root was just written)
    keeps the default-pose estimate.
    """
    import torch
    try:
        bodies = _t(asset.data.body_pos_w)[ids]
    except (AttributeError, ValueError, IndexError, TypeError):
        return
    if bodies.ndim != 3 or not bool(torch.isfinite(bodies).all()) or not torch.allclose(bodies[:, 0], pos, atol=1e-3):
        return
    gap = LYING_CLEARANCE - (bodies[..., 2] - ground_under(env, spec, ids, bodies[..., :2])).min(dim=1).values
    shift = torch.where(static, gap, torch.clamp(gap, min=0.0))
    if bool((shift.abs() > 1e-6).any()):
        placed = pos.clone()
        placed[:, 2] += shift
        _ilc.write_root_pose(asset, torch.cat((placed, quat), dim=-1), env_ids=ids)


def _level(fraction):
    """0 at nothing, 1 at full: exp-shaped like HumanUP's ``exp(height) - 1``, scaled to the robot's own size."""
    import torch
    return (torch.exp(torch.clamp(fraction, 0.0, 1.0)) - 1.0) / (math.e - 1.0)


def height_level(env, spec, asset_name='robot'):
    """How high the body is, every step: the mean of two 0..1 levels, the base against the standing height and the
    topmost body of the default pose against its own standing height (HumanUP's base and head height rewards)."""
    import torch
    tracker = state(env, spec)
    tracker.update(env, asset_name)
    asset = env.scene[asset_name]
    if tracker.offsets is None:
        tracker.offsets = _body_offsets(env, asset)
    top = int(torch.argmax(tracker.offsets[:, 2]))
    stand = float(spec['stand_height'])
    z = _t(asset.data.body_pos_w)[:, top, 2] - tracker.floor(env, asset_name)
    return 0.5 * (_level(tracker.height / stand) + _level(z / (stand + float(tracker.offsets[top, 2]))))


def upright_progress(env, spec, asset_name='robot'):
    tracker = state(env, spec)
    tracker.update(env, asset_name)
    return tracker.progress('up') / float(env.step_dt)


def height_progress(env, spec, asset_name='robot'):
    tracker = state(env, spec)
    tracker.update(env, asset_name)
    return tracker.progress('h') / float(env.step_dt)


def stand_pose_when_upright(env, spec, asset_name='robot'):
    import torch
    tracker = state(env, spec)
    tracker.update(env, asset_name)
    data = env.scene[asset_name].data
    error = torch.mean(torch.square(_t(data.joint_pos) - _t(data.default_joint_pos)), dim=1)
    lo = float(spec['band'][0])
    upright = torch.clamp((tracker.up - math.cos(FALLEN_TILT)) / (1.0 - math.cos(FALLEN_TILT)), 0.0, 1.0)
    high = torch.clamp(tracker.height / lo, 0.0, 1.0)
    return torch.exp(-error / 0.25) * upright * high


def recovered(env, spec, asset_name='robot'):
    tracker = state(env, spec)
    tracker.update(env, asset_name)
    return tracker.bounty



def recovering(env, asset_name='robot'):
    """Recovery's phase per env (None before its first reset): on while a Recovery start is down."""
    tracker = getattr(env, '_unitport_recovery', None)
    if tracker is None:
        return None
    tracker.update(env, asset_name)
    return tracker.recovering


def recovery_rate(env):
    """1 where the episode got up (upright, in band, held) within Rise within, else 0."""
    tracker = state(env)
    on_time = tracker.success & (tracker.success_t <= float(tracker.spec['rise_s']) + 1e-6)
    return on_time.float()


def time_to_recover(env, window_s):
    """Seconds from the reset to recovered; an episode that never got up counts the whole window."""
    import torch
    tracker = state(env)
    window = torch.as_tensor(window_s, dtype=tracker.success_t.dtype, device=tracker.success_t.device).expand_as(tracker.success_t)
    return torch.where(tracker.success, tracker.success_t, window)


def second_failure_rate(env):
    """1 where the body fell again after it had recovered."""
    tracker = state(env)
    return (tracker.success & tracker.refell).float()


def height_error(env, asset_name='robot'):
    """Distance of the base outside the stand-height band (m)."""
    import torch
    tracker = state(env)
    _, height = tracker.measure(env, asset_name)
    lo, hi = float(tracker.spec['band'][0]), float(tracker.spec['band'][1])
    return torch.clamp(lo - height, min=0.0) + torch.clamp(height - hi, min=0.0)


def pose_error(env, asset_name='robot'):
    """Root-mean-square joint distance from the Idle pose (rad)."""
    import torch
    data = env.scene[asset_name].data
    return torch.sqrt(torch.mean(torch.square(_t(data.joint_pos) - _t(data.default_joint_pos)), dim=1))
