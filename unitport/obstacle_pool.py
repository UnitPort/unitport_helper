# -*- coding: utf-8 -*-
"""Playground obstacles for the local review: the helper twin of js/sim/obstacle_pool.mjs (PGO-1, LDR-D7).

The slots and the placement rule come from the bundle's recorded env.yaml (``events.up_obstacles_place``), never
from the canvas. Each slot is a mocap body in the review model; every reset samples a new layout with the training
rule over its full active range (no curriculum on replay), and crossing obstacles move once per control step. A
layout is SAMPLED, not a copy of any training episode. backend/tests/test_helper_ray_replay_parity.py runs this and
the page module on one fixture with one generator.
"""
from __future__ import annotations

import math

HIDE_Z, LIFT = 300, 0.03


def _fail(message):
    raise ValueError('Obstacles: ' + message)


def _num(x):
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def parse_recorded_obstacles(env):
    """js parseRecordedObstacles: None when the bundle trained without obstacles."""
    place = (env.get('events') or {}).get('up_obstacles_place')
    if not place:
        return None
    p = place.get('params') or {}
    names = p.get('names') or []
    if not isinstance(names, list) or not names:
        _fail('the recorded placement event names no slots')
    slots = []
    for k, name in enumerate(names):
        spawn = ((env.get('scene') or {}).get(name) or {}).get('spawn')
        if not isinstance(spawn, dict) or not isinstance(spawn.get('func'), str):
            _fail('slot ' + str(name) + ' is not recorded')
        if spawn['func'].endswith(':spawn_cuboid'):
            size = spawn['size']
            slots.append({'name': name, 'shape': 'box', 'half': [v / 2 for v in size], 'radius': p['radii'][k], 'height': size[2]})
        elif spawn['func'].endswith(':spawn_cylinder'):
            r, h = spawn['radius'], spawn['height']
            slots.append({'name': name, 'shape': 'cylinder', 'half': [r, r, h / 2], 'radius': p['radii'][k], 'height': h})
        else:
            _fail('slot ' + str(name) + ' has an unsupported shape')
    return {'slots': slots, 'spec': p.get('spec'), 'crossing': bool((env.get('events') or {}).get('up_obstacles_cross'))}


def obstacle_worldbody_xml(rec):
    """js obstacleWorldbodyXml: one parked mocap body per slot, on the scene's collision group."""
    out = []
    for k, s in enumerate(rec['slots']):
        geom = ('type="box" size="' + ' '.join(_num(v) for v in s['half']) + '"' if s['shape'] == 'box'
                else 'type="cylinder" size="' + _num(s['half'][0]) + ' ' + _num(s['half'][2]) + '"')
        out.append('<body name="up_obstacle_%d" mocap="true" pos="0 0 %s">' % (k, _num(HIDE_Z + 3 * k))
                   + '<geom name="up_obstacle_%d_geom" %s contype="1" conaffinity="1" group="4"/></body>' % (k, geom))
    return '\n'.join(out)


def _sample_offset(area, heading, clearance, rand):
    u, v = rand(), rand()
    if area['kind'] == 'ring':
        lo, hi = max(area['inner'], clearance), area['outer']
        r, th = math.sqrt(lo * lo + u * (hi * hi - lo * lo)), v * 2 * math.pi
        return [r * math.cos(th), r * math.sin(th)]
    if area['kind'] == 'corridor':
        x, y = clearance + u * max(area['length'] - clearance, 1e-3), (v - 0.5) * area['width']
        return [math.cos(heading) * x - math.sin(heading) * y, math.sin(heading) * x + math.cos(heading) * y]
    return [(u * 2 - 1) * area['half'], (v * 2 - 1) * area['half']]


class ObstaclePool:
    """js createObstaclePool: the training placement rule, full active range; ``rand`` is a [0, 1) generator."""

    def __init__(self, model, data, rec, rand):
        import mujoco
        self.d, self.rec, self.rand, self.spec = data, rec, rand, rec['spec']
        self.ids = []
        for k in range(len(rec['slots'])):
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'up_obstacle_%d' % k)
            mocap = int(model.body_mocapid[body]) if body >= 0 else -1
            if mocap < 0:
                _fail('slot %d is absent from the loaded scene' % k)
            self.ids.append(mocap)
        n = self.count = len(self.ids)
        self.active, self.pos, self.vel, self.centre = [False] * n, [None] * n, [[0.0, 0.0] for _ in range(n)], [0.0, 0.0]

    def _write(self, k, x, y, z, yaw):
        i = self.ids[k]
        self.d.mocap_pos[i] = [x, y, z]
        self.d.mocap_quat[i] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]

    def place(self, robot_xy, robot_yaw, ground_z):
        rand, spec, slots = self.rand, self.spec, self.rec['slots']
        self.centre = [float(robot_xy[0]), float(robot_xy[1])]
        lo, hi = spec['active']
        count = lo + math.floor(rand() * (hi - lo + 1))
        placed = []
        for k in range(self.count):
            self.active[k], self.vel[k] = False, [0.0, 0.0]
            if k < count:
                t = 0
                while t < 12 and not self.active[k]:
                    t += 1
                    c = _sample_offset(spec['area'], robot_yaw, spec['clearance'] + slots[k]['radius'], rand)
                    if math.hypot(c[0], c[1]) < spec['clearance'] + slots[k]['radius']:
                        continue
                    if any(math.hypot(c[0] - self.pos[j][0], c[1] - self.pos[j][1]) - slots[j]['radius'] - slots[k]['radius']
                           < spec['min_spacing'] for j in placed):
                        continue
                    self.pos[k], self.active[k] = c, True
                    placed.append(k)
            if self.active[k]:
                if self.rec['crossing']:
                    sp = spec['speed'][0] + rand() * (spec['speed'][1] - spec['speed'][0])
                    ang = robot_yaw + (-1 if rand() < 0.5 else 1) * math.pi / 2 + (rand() - 0.5)
                    self.vel[k] = [sp * math.cos(ang), sp * math.sin(ang)]
                self._write(k, self.centre[0] + self.pos[k][0], self.centre[1] + self.pos[k][1],
                            ground_z + slots[k]['height'] / 2 + LIFT, rand() * 2 * math.pi)
            else:
                self._write(k, 0, 0, HIDE_Z + 3 * k, 0)

    def cross(self, dt):
        a = self.spec['area']
        reach = next((a[key] for key in ('outer', 'length', 'half') if a.get(key) is not None), 4)
        for k in range(self.count):
            if not self.active[k] or (not self.vel[k][0] and not self.vel[k][1]):
                continue
            i = self.ids[k]
            x, y = self.d.mocap_pos[i][0] + self.vel[k][0] * dt, self.d.mocap_pos[i][1] + self.vel[k][1] * dt
            if math.hypot(x - self.centre[0], y - self.centre[1]) > reach:
                self.vel[k] = [-self.vel[k][0], -self.vel[k][1]]
                continue
            self.d.mocap_pos[i][0], self.d.mocap_pos[i][1] = x, y

    def shift(self, dx, dy):
        """A periodic rebase moved every mocap body back by (dx, dy): the placement centre moves with them."""
        self.centre = [self.centre[0] - dx, self.centre[1] - dy]

    def clearance(self, robot_xy, cap=10.0):
        best = cap
        for k in range(self.count):
            if self.active[k]:
                i = self.ids[k]
                best = min(best, math.hypot(robot_xy[0] - self.d.mocap_pos[i][0], robot_xy[1] - self.d.mocap_pos[i][1])
                           - self.rec['slots'][k]['radius'])
        return max(best, 0.0)
