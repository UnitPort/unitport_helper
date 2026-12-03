# -*- coding: utf-8 -*-
"""LiDAR for the local review: the helper twin of js/sim/ray_scanner.mjs (SEN-13, LDR-10).

The rig of every ``ray__`` policy row (and of every CNN image input) is read from the bundle's recorded env.yaml,
never from the canvas. Rays are cast with ``mujoco.mj_multiRay`` from the mount body against a private copy of the
model in which the robot (and every obstacle the rig does not target) sits in a geom group the cast leaves out, so a
ray never meets them, as in training and in the page's robot-free ray world (frontend/sim/ray_world.ts). The live
model, which the viewer draws, is never touched. The result is encoded by
sensor_repr.py, the twin of js/sim/sensor_repr.mjs. The sensor view adds dropout, range noise, the rate hold and the
latency in the page's order with the page's seeded generator, so the same bundle on the same world reads the same
numbers here and in the page. backend/tests/test_helper_ray_replay_parity.py runs both on one fixture.
"""
from __future__ import annotations

import copy
import math
import re

import numpy as np

from . import sensor_repr as sr

MAX_RAYS = 20000
RAY_FUNC_SUFFIX = ':_UpRaySensorObs'
RAY_SOURCE = 'unitport_env_cfg._UpRaySensorObs'


def _fail(message):
    raise ValueError('LiDAR: ' + message)


def quat_from_rpy_deg(rpy):
    r, p, y = (a * math.pi / 360 for a in rpy)
    cr, sr_, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return [cr * cp * cy + sr_ * sp * sy, sr_ * cp * cy - cr * sp * sy, cr * sp * cy + sr_ * cp * sy,
            cr * cp * sy - sr_ * sp * cy]


def rotate(q, v):
    """Rotate (N, 3) or (3,) by the (w, x, y, z) quaternion q, the page's formula term by term."""
    w, x, y, z = (float(c) for c in q)
    v = np.asarray(v, dtype=np.float64)
    vx, vy, vz = v[..., 0], v[..., 1], v[..., 2]
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return np.stack([vx + w * tx + y * tz - z * ty, vy + w * ty + z * tx - x * tz, vz + w * tz + x * ty - y * tx], axis=-1)


def mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return [aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw]


def rng(seed):
    """The page's xorshift32 (ray_scanner.mjs rng), bit for bit: JS >> is the arithmetic shift of the int32 view."""
    state = [(int(seed) & 0xFFFFFFFF) or 1]

    def nxt():
        s = state[0]
        s ^= (s << 13) & 0xFFFFFFFF
        signed = s - (1 << 32) if s & 0x80000000 else s
        s = (s ^ (signed >> 17)) & 0xFFFFFFFF
        s = (s ^ (s << 5)) & 0xFFFFFFFF
        state[0] = s
        return s / 4294967296

    return nxt


_OBSTACLE_TARGET = re.compile(r'/Obstacle_[^/]*$')
_ENTITY_TARGET = re.compile(r'/SceneEntity_\d+(/|$)')


def _recorded_targets(sensor, pattern):
    """js recordedTargets: whether any recorded target path (a string or a RaycastTargetCfg's prim_expr) matches."""
    for t in sensor.get('mesh_prim_paths') or []:
        path = t if isinstance(t, str) else str(t.get('prim_expr') or '') if isinstance(t, dict) else ''
        if pattern.search(path):
            return True
    return False


def recorded_noise(sensors, key, group, term_noise):
    """js recordedNoise: the noise the run ended and was evaluated at (deploy_contract.sensors), else the term's.

    The recorded term param is the authored noise; the sensor-noise curriculum scales it, and the compiler records the
    end level's noise on the contract. A contract without a sensors block predates the curriculum.
    """
    if not isinstance(sensors, list):
        return term_noise or {}
    for s in sensors:
        if isinstance(s, dict) and s.get('kind') == 'lidar' and s.get('policy') != 'lower' and (
                s.get('observation') == key if group == 'policy' else s.get('input') == key):
            if not isinstance(s.get('noise'), dict):
                break
            return s['noise']
    _fail(key + ' has no recorded sensor spec in the bundle contract')


def parse_recorded_rays(env, obs_terms, image_inputs=None, sensors=None):
    """js parseRecordedRays: each ray__ row's rig (policy group) and each CNN image's rig (its own group).

    ``sensors`` is the bundle's deploy_contract.sensors (js: ``deploy.sensors``), the source of each rig's noise."""
    out = {}
    names = [(t['name'], 'policy', t['name']) for t in obs_terms or [] if str(t.get('name') or '').startswith('ray__')]
    names += [(img['input'], img['input'], img['term']) for img in image_inputs or []]
    scene = env.get('scene') or {}
    robot_path = (scene.get('robot') or {}).get('prim_path')
    for key, group, name in names:
        term = ((env.get('observations') or {}).get(group) or {}).get(name)
        if not isinstance(term, dict) or not isinstance(term.get('func'), str) or not term['func'].endswith(RAY_FUNC_SUFFIX):
            _fail(name + ' is not a recorded lidar term')
        p = term.get('params') or {}
        sensor = scene.get(p.get('sensor_name')) if isinstance(p.get('sensor_name'), str) else None
        if (not isinstance(sensor, dict) or not isinstance(sensor.get('prim_path'), str) or not isinstance(robot_path, str)
                or not sensor['prim_path'].startswith(robot_path + '/')):
            _fail(name + ' sensor must be mounted on a recorded robot body')
        pat = sensor.get('pattern_cfg') or {}
        off = sensor.get('offset') or {}
        rot, pos = off.get('rot'), off.get('pos')
        if not isinstance(rot, list) or len(rot) != 4 or not isinstance(pos, list) or len(pos) != 3:
            _fail(name + ' mount offset is not recorded')
        nonrep = (p.get('pattern') or {}).get('preset') == 'nonrepetitive'
        vf, hf = pat.get('vertical_fov_range') or [None, None], pat.get('horizontal_fov_range') or [None, None]
        fov = p.get('fov') or [None] * 4
        pattern = ({'preset': 'nonrepetitive', 'points': p['pattern'].get('points'), 'v_fov_lo': fov[0], 'v_fov_hi': fov[1],
                    'h_fov_lo': fov[2], 'h_fov_hi': fov[3]} if nonrep else
                   {'preset': 'uniform', 'channels': pat.get('channels'), 'v_fov_lo': vf[0], 'v_fov_hi': vf[1],
                    'h_fov_lo': hf[0], 'h_fov_hi': hf[1], 'h_res': pat.get('horizontal_res')})
        out[key] = {
            'term': name, 'sensor_name': p.get('sensor_name'), 'body_name': sensor['prim_path'].split('/')[-1],
            'mount': {'pos': list(pos), 'quat_wxyz': [rot[3], rot[0], rot[1], rot[2]]},
            'pattern': pattern, 'range': {'max': sensor.get('max_distance')}, 'repr': p.get('repr'),
            'layout': p.get('layout'), 'view': p.get('view'), 'noise': recorded_noise(sensors, key, group, p.get('noise')),
            'hold_steps': p.get('hold_steps') or 1, 'delay_steps': p.get('delay_steps') or 0,
            'targets_obstacles': _recorded_targets(sensor, _OBSTACLE_TARGET),
            'targets_entities': _recorded_targets(sensor, _ENTITY_TARGET),
        }
        if p.get('layout') != ('flat' if group == 'policy' else 'grid'):
            _fail(name + ' uses a layout the player does not assemble')
    return out


def semantic(rig):
    """The policy-interface row the compiler declares for this rig (ray_sensor_emit.semantic), read off the recording."""
    return {'source': RAY_SOURCE, 'unit': '1', 'frame': 'body', 'encoding': 'lidar_' + str((rig['repr'] or {}).get('kind')),
            'params': {'sensor': rig['sensor_name'], 'repr': rig['repr'], 'layout': rig['layout']}}


def uniform_dirs(p):
    """Uniform pattern: channels x steps in the sensor frame (Isaac Lab lidar_pattern's count rule)."""
    span = p['h_fov_hi'] - p['h_fov_lo']
    full = abs(abs(span) - 360) < 1e-6
    num = math.ceil(span / p['h_res']) + 1
    steps = num - 1 if full else num
    out = []
    for i in range(p['channels']):
        el = (p['v_fov_lo'] if p['channels'] == 1 else
              p['v_fov_lo'] + i * (p['v_fov_hi'] - p['v_fov_lo']) / (p['channels'] - 1)) * math.pi / 180
        for j in range(steps):
            az = (p['h_fov_lo'] + j * span / (num - 1)) * math.pi / 180
            out.append([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    return np.asarray(out, dtype=np.float64).reshape(-1, 3)


def _multi_ray_call(mujoco):
    """mj_multiRay gained a ``normal`` argument in MuJoCo 3.3; take whichever signature this install has."""
    doc = mujoco.mj_multiRay.__doc__ or ''
    if 'normal' in doc.split(')')[0]:
        return lambda m, d, pnt, vec, group, skip, ids, dist, n, cut: mujoco.mj_multiRay(m, d, pnt, vec, group, 1, skip, ids,
                                                                                      dist, None, n, cut)
    return lambda m, d, pnt, vec, group, skip, ids, dist, n, cut: mujoco.mj_multiRay(m, d, pnt, vec, group, 1, skip, ids, dist,
                                                                                  n, cut)


class RayScanner:
    """js createRayScanner: one rig on one body; the spec comes from the bundle (parse_recorded_rays)."""

    def __init__(self, model, data, spec, body_index, robot_bodies, seed=1, geomgroup=None):
        import mujoco
        self._mj, self.m, self.d, self.spec = mujoco, model, data, spec
        if not isinstance(body_index, int) or body_index < 0:
            _fail('the mount body is absent from the loaded model')
        p, self.r = spec['pattern'], spec['repr']
        self.nonrep = p['preset'] == 'nonrepetitive'
        self.fov = [p['v_fov_lo'], p['v_fov_hi'], p['h_fov_lo'], p['h_fov_hi']]
        self.q_mount = spec['mount'].get('quat_wxyz') or quat_from_rpy_deg(spec['mount'].get('rpy') or [0, 0, 0])
        self.t_mount = spec['mount'].get('pos') or [0, 0, 0]
        self.frame = 0
        self.dirs = sr.golden_dirs(p['points'], self.fov, 0) if self.nonrep else uniform_dirs(p)
        self.n = len(self.dirs)
        if self.n < 1 or self.n > MAX_RAYS:
            _fail('ray count outside the browser budget')
        self.body = body_index
        robot = np.zeros(model.nbody, dtype=bool)
        robot[[int(b) for b in robot_bodies]] = True
        wanted = np.asarray(geomgroup if geomgroup is not None else [1] * 6, dtype=np.uint8)
        groups = np.clip(np.asarray(model.geom_group), 0, 5)
        skip = robot[np.asarray(model.geom_bodyid)] | (wanted[groups] == 0)
        # The cast model: the same geometry, the skipped geoms moved to group 5, which the mask leaves out.
        self._rm = copy.copy(model)
        self._rm.geom_group[:] = np.where(skip, 5, 0)
        self.group = np.asarray([1, 0, 0, 0, 0, 0], dtype=np.uint8)
        self.rand = rng(seed or 1)
        self.hold = max(1, int(spec.get('hold_steps') or 1))
        self.delay = max(0, int(spec.get('delay_steps') or 0))
        self.ring, self.count, self.last = [], 0, None
        self._ids = np.zeros(self.n, dtype=np.int32)
        self._dist = np.zeros(self.n, dtype=np.float64)
        self._cast = _multi_ray_call(mujoco)
        self.pnt = np.zeros(3)
        self.vec = np.zeros((self.n, 3))
        self.dim = sr.repr_dim(self.r)

    def cast(self):
        b, d = self.body, self.d
        q_body = [float(v) for v in d.xquat[b]]
        qs = mul(q_body, self.q_mount)
        self.pnt = np.asarray(d.xpos[b], dtype=np.float64) + rotate(q_body, self.t_mount)
        self.vec = rotate(qs, self.dirs)
        flat = np.ascontiguousarray(self.vec.reshape(-1))
        cap = float(self.spec['range']['max'])
        self._cast(self._rm, d, self.pnt, flat, self.group, -1, self._ids, self._dist, self.n, cap)
        dist = self._dist.copy()
        out, hit = np.full(self.n, cap), np.zeros(self.n, dtype=np.uint8)
        clear = (dist >= 0) & (dist <= cap)
        out[clear], hit[clear] = dist[clear], 1
        return out, hit

    def _encode(self, dv, hit, base_pos, base_yaw):
        r = self.r
        if r['kind'] == 'range_image':
            cells = sr.range_cells(self.dirs, r['rows'], r['cols'], self.fov)
            return sr.range_image(dv, hit, cells, r['rows'], r['cols'], r['d_min'], r['d_max'])
        pts = self.pnt[None, :] + self.vec * np.asarray(dv, dtype=np.float64)[:, None]
        return sr.height_grid(pts, hit, base_pos, base_yaw, r)

    def sample(self, base_pos, base_yaw, blank=False, exact=False):
        """One frame: (obs, raw, view, exact) as the page's sample() returns them."""
        dv, hit = self.cast()
        if blank:
            hit[:] = 0
        exact_view = self._encode(dv.copy(), hit.copy(), base_pos, base_yaw) if exact else None
        if self.spec.get('view') == 'sensor':
            noise = self.spec.get('noise') or {}
            drop, std, rand = float(noise.get('dropout') or 0), float(noise.get('range_std') or 0), self.rand
            if drop > 0 or std > 0:
                for i in range(self.n):
                    if drop > 0 and rand() < drop:
                        hit[i] = 0
                    if std > 0:
                        u, v = max(rand(), 1e-12), rand()
                        dv[i] = max(0.0, dv[i] + std * math.sqrt(-2 * math.log(u)) * math.cos(2 * math.pi * v))
        raw = {'dist': dv.copy(), 'hit': hit.copy(), 'origin': self.pnt.tolist(), 'dirs': self.vec.reshape(-1).copy()}
        value, mask = self._encode(dv, hit, base_pos, base_yaw)
        obs = sr.layout(value, mask, bool(self.r.get('with_mask')))
        if self.spec.get('view') == 'sensor' and (self.delay > 0 or self.hold > 1):
            if not self.ring:
                self.ring, self.last = [obs] * (self.delay + 1), obs
            self.ring = ([obs] + self.ring)[:self.delay + 1]
            if self.count % self.hold == 0:
                self.last = self.ring[self.delay]
            self.count += 1
            obs = self.last
        if self.nonrep:
            self.frame += 1
            self.dirs = sr.golden_dirs(self.spec['pattern']['points'], self.fov, self.frame)
        return obs, raw, (value, mask), exact_view

    def reset(self):
        self.ring, self.count, self.last = [], 0, None
