# -*- coding: utf-8 -*-
"""The training terrain and the height scanner for the local review (sim_review.py).

The canvas hands over the scene instance the in-page player resolves (``unitport.scene_instance/v1``, realized by
the terrain service from the recorded recipe); this module turns its collision geometry into MJCF geoms exactly as
js/sim/scene_runtime.mjs ``sceneToModelOptions`` does (periodic tiles included), composes them into the robot model,
and rebuilds ``height_scan`` the way js/sim/scene_observation.mjs does over a port of scene_runtime ``sampleHeight``.
backend/tests/test_helper_height_scan.py holds both sides together.

An authored scene (``unitport.scene_instance/v2``) carries its MuJoCo projection (backend scene_asset/mjcf.py, the
bytes of the training bundle's ``scene_world.xml``): its static geoms and its free bodies go into the model as they
are, the free bodies last so the robot keeps the first free joint (scene_editor_design.md Part 8 P4, S4).

Nothing here invents terrain: without an instance a policy that reads ``height_scan`` is refused by name.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

SCENE_SCHEMA = 'unitport.scene_instance/v1'
SCENE_SCHEMA_V2 = 'unitport.scene_instance/v2'
SCENE_MJCF_SCHEMA = 'unitport.scene_mjcf/v1'
SCENE_GROUP = 4
_HASH = re.compile(r'^sha256:[0-9a-f]{64}$')
_ENTITY_BODY = re.compile(r'^up_entity_\d{3}$')
_PRIMITIVES = ('box', 'sphere', 'cylinder', 'capsule', 'ellipsoid')


def _fail(message):
    raise ValueError('review_terrain: ' + message)


def _numbers(value, length, name):
    if not isinstance(value, list) or (length is not None and len(value) != length):
        _fail(name + ' must be a numeric array of the declared length')
    for v in value:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            _fail(name + ' contains a non-finite number')
    return value


def _mesh(mesh, name):
    if not isinstance(mesh, dict):
        _fail(name + ' is missing')
    v, f = _numbers(mesh.get('vertices'), None, name + '.vertices'), _numbers(mesh.get('faces'), None, name + '.faces')
    if len(v) < 9 or len(v) % 3 or len(f) < 3 or len(f) % 3:
        _fail(name + ' is not a triangle mesh')
    if any(int(i) != i or i < 0 or i >= len(v) // 3 for i in f):
        _fail(name + ' has an invalid face index')


def validate_instance(inst):
    """The checks js/sim/scene_runtime.mjs validateSceneInstance makes on the geometry this module reads."""
    if not isinstance(inst, dict) or inst.get('schema') not in (SCENE_SCHEMA, SCENE_SCHEMA_V2):
        _fail('expected a ' + SCENE_SCHEMA + ' or ' + SCENE_SCHEMA_V2 + ' scene instance')
    bodies = _projection(inst) if inst['schema'] == SCENE_SCHEMA_V2 else None
    if not _HASH.match(str(inst.get('content_hash') or '')) or inst.get('id') != inst.get('content_hash'):
        _fail('id/content_hash must be the same SHA-256 identity')
    _numbers(inst.get('origin'), 3, 'origin')
    b = _numbers(inst.get('bounds'), 6, 'bounds')
    if any(b[i] > b[i + 3] for i in range(3)):
        _fail('bounds are inverted')
    mode = inst.get('boundary_mode') or 'finite'
    if mode not in ('finite', 'periodic'):
        _fail('boundary_mode must be finite or periodic')
    if mode == 'periodic':
        p = _numbers(inst.get('period'), 4, 'period')
        if not (p[2] > p[0] and p[3] > p[1]):
            _fail('period must have positive XY dimensions')
    elif inst.get('period') is not None:
        _fail('finite scenes cannot declare a period')
    meshes = inst.get('meshes')
    if not isinstance(meshes, list) or not meshes:
        _fail('visual meshes are missing')
    for i, mesh in enumerate(meshes):
        _mesh(mesh, 'meshes[%d]' % i)
        if mesh.get('entity') is not None and not (bodies and mesh['entity'] in bodies):
            _fail('meshes[%d] names a body the projection does not carry' % i)
    shapes = inst.get('collision')
    if not isinstance(shapes, list) or not shapes:
        _fail('collision geometry is missing')
    for i, s in enumerate(shapes):
        name = 'collision[%d]' % i
        if not isinstance(s, dict):
            _fail(name + ' is missing')
        if s.get('pos') is not None:
            _numbers(s['pos'], 3, name + '.pos')
        if s.get('quat') is not None:
            q = _numbers(s['quat'], 4, name + '.quat')
            if abs(math.sqrt(sum(v * v for v in q)) - 1) > 1e-4:
                _fail(name + '.quat must be a unit quaternion in w,x,y,z order')
        t = s.get('type')
        if s.get('friction') is not None:
            fr = s['friction']
            if isinstance(fr, bool) or not isinstance(fr, (int, float)) or not math.isfinite(fr) or fr < 0:
                _fail(name + ' has invalid friction')
        if t == 'mesh':
            _mesh(s, name)
        elif t in _PRIMITIVES:
            _numbers(s.get('size'), 3 if t in ('box', 'ellipsoid') else 1 if t == 'sphere' else 2, name + '.size')
            if any(v <= 0 for v in s['size']):
                _fail(name + ' needs positive sizes')
            _numbers(s.get('pos'), 3, name + '.pos')
        elif t == 'plane':
            _numbers(s.get('pos'), 3, name + '.pos')
            if s.get('quat') is not None and not s.get('infinite'):
                _fail(name + ': a bounded legacy plane uses world +Z')
        elif t == 'hfield':
            if not all(isinstance(s.get(k), int) and s[k] >= 2 for k in ('nrow', 'ncol')):
                _fail(name + ' has invalid dimensions')
            h = _numbers(s.get('heights'), s['nrow'] * s['ncol'], name + '.heights')
            if any(v < 0 or v > 1 for v in h):
                _fail(name + ' heights must be normalized to [0,1]')
            if any(v <= 0 for v in _numbers(s.get('size'), 4, name + '.size')):
                _fail(name + ' needs positive hfield dimensions')
            _numbers(s.get('pos'), 3, name + '.pos')
            if s.get('quat') is not None:
                _fail(name + ': hfields must be aligned with world XY')
        else:
            _fail(name + ' has unsupported type ' + str(t))
    if bodies is not None and mode != 'finite':
        _fail('an authored scene is finite')
    return inst


def _projection(inst):
    """js scene_runtime ``projection``: the MuJoCo fragments and their entities, checked before any model is built."""
    p = inst.get('mjcf')
    if not isinstance(p, dict) or p.get('schema') != SCENE_MJCF_SCHEMA:
        _fail('mjcf projection is missing')
    for key in ('asset', 'worldbody', 'bodies'):
        if not isinstance(p.get(key), str):
            _fail('mjcf.' + key + ' must be XML text')
    if not p['worldbody'].strip():
        _fail('mjcf.worldbody has no static geometry')
    if not _HASH.match(str(p.get('digest') or '')):
        _fail('mjcf.digest must be a SHA-256 identity')
    if not isinstance(p.get('entities'), list) or not isinstance(p.get('held'), list):
        _fail('mjcf entities and held must be arrays')
    bodies = set()
    for i, e in enumerate(p['entities']):
        name = 'mjcf.entities[%d]' % i
        if not isinstance(e, dict) or not isinstance(e.get('name'), str) \
                or not _ENTITY_BODY.match(str(e.get('body') or '')) or e['body'] in bodies:
            _fail(name + ' needs a name and a unique body')
        _numbers(e.get('pos'), 3, name + '.pos')
        q = _numbers(e.get('quat_xyzw'), 4, name + '.quat_xyzw')
        if abs(math.sqrt(sum(v * v for v in q)) - 1) > 1e-4:
            _fail(name + '.quat_xyzw must be a unit quaternion')
        if not isinstance(e.get('parts'), list) or not e['parts']:
            _fail(name + ' has no parts')
        if ('<body name="' + e['body'] + '"') not in p['bodies']:
            _fail(name + ' is absent from mjcf.bodies')
        bodies.add(e['body'])
    rows = (inst.get('spawn') or {}).get('rows')
    if not isinstance(rows, list) or not rows:
        _fail('spawn.rows is missing')
    for i, row in enumerate(rows):
        _numbers(row, 6, 'spawn.rows[%d]' % i)
    return bodies


def boundary(inst):
    mode = inst.get('boundary_mode') or 'finite'
    p = inst.get('period') if mode == 'periodic' else None
    return mode, p, (p[2] - p[0]) if p else None, (p[3] - p[1]) if p else None


def rebase(inst, x, y):
    """js computeSceneRebase: the whole-period shift that brings (x, y) back into the period, or no shift."""
    mode, p, w, h = boundary(inst)
    if mode != 'periodic':
        return (0.0, 0.0), False
    cells = (math.floor((x - p[0]) / w), math.floor((y - p[1]) / h))
    return (cells[0] * w, cells[1] * h), cells != (0, 0)


def _layout(inst, margin, max_tiles):
    mode, p, w, h = boundary(inst)
    radii = (max(1, math.ceil(margin / w)), max(1, math.ceil(margin / h))) if mode == 'periodic' else (0, 0)
    count = (2 * radii[0] + 1) * (2 * radii[1] + 1)
    if count > max_tiles:
        _fail('scene period is too small for the requested neighborhood (%d tiles, budget %d)' % (count, max_tiles))
    b = inst['bounds']
    q = p or [b[0], b[1], b[3], b[4]]
    extra = margin if mode == 'periodic' else 0
    return {'mode': mode, 'coverage': [q[0] - extra, q[1] - extra, q[2] + extra, q[3] + extra]}


def _rotate(q, v):
    w, x, y, z = q
    t = (2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0]))
    return (v[0] + w * t[0] + y * t[2] - z * t[1], v[1] + w * t[1] + z * t[0] - x * t[2],
            v[2] + w * t[2] + x * t[1] - y * t[0])


def shape_bounds(s):
    """js sceneShapeBounds: conservative world-space bounds of one collision shape."""
    t = s['type']
    if s.get('vertices'):
        v = s['vertices']
        b = [min(v[a::3]) for a in range(3)] + [max(v[a::3]) for a in range(3)]
    elif t == 'hfield':
        b = [-s['size'][0], -s['size'][1], -s['size'][3], s['size'][0], s['size'][1], s['size'][2]]
    elif t in ('box', 'ellipsoid'):
        b = [-v for v in s['size']] + list(s['size'])
    elif t in ('sphere', 'cylinder', 'capsule'):
        r = s['size'][0]
        z = r if t == 'sphere' else s['size'][1] + (r if t == 'capsule' else 0)
        b = [-r, -r, -z, r, r, z]
    else:
        _fail('unbounded scene shape needs explicit handling')
    pos, q = s.get('pos') or [0, 0, 0], s.get('quat')
    if not q:
        return [v + pos[i % 3] for i, v in enumerate(b)]
    out = [math.inf] * 3 + [-math.inf] * 3
    for c in range(8):
        r = _rotate(q, (b[3 if c & 1 else 0], b[4 if c & 2 else 1], b[5 if c & 4 else 2]))
        for a in range(3):
            out[a] = min(out[a], r[a] + pos[a])
            out[a + 3] = max(out[a + 3], r[a] + pos[a])
    return out


def _tile_offsets(inst, layout, bounds):
    mode, _p, w, h = boundary(inst)
    if mode == 'finite':
        return [(0.0, 0.0, 0.0)]
    c, eps = layout['coverage'], 1e-9
    x0, x1 = math.ceil((c[0] - bounds[3] + eps) / w), math.floor((c[2] - bounds[0] - eps) / w)
    y0, y1 = math.ceil((c[1] - bounds[4] + eps) / h), math.floor((c[3] - bounds[1] - eps) / h)
    if (x1 - x0 + 1) * (y1 - y0 + 1) > 121:
        _fail('scene shape needs too many periodic copies')
    return [(x * w, y * h, 0.0) for y in range(y0, y1 + 1) for x in range(x0, x1 + 1)]


def scene_geoms(inst, margin=8.0, max_tiles=81):
    """js sceneToModelOptions as data: (assets, geoms), each a list of {tag, attributes}; no implicit floor."""
    validate_instance(inst)
    layout = _layout(inst, margin, max_tiles)
    env = (inst.get('recipe') or {}).get('environment') or {}
    sliding = env.get('friction_dynamic', env.get('friction_static'))
    if sliding is not None and (not isinstance(sliding, (int, float)) or not math.isfinite(sliding) or sliding < 0):
        _fail('scene sliding friction must be finite and nonnegative')
    assets, geoms = [], []
    for index, s in enumerate(inst['collision']):
        name = 'up_scene_%d' % index
        coefficient = s.get('friction', sliding)
        contact = {'contype': 1, 'conaffinity': 1, 'group': SCENE_GROUP}
        if coefficient is not None:
            contact['friction'] = [coefficient, 0.005, 0.0001]
        if s['type'] == 'mesh':
            assets.append({'tag': 'mesh', 'name': name, 'vertex': list(s['vertices']), 'face': list(s['faces'])})
        elif s['type'] == 'hfield':
            n, c = s['nrow'], s['ncol']
            elevation = [s['heights'][row * c + col] for row in range(n - 1, -1, -1) for col in range(c)]
            assets.append({'tag': 'hfield', 'name': name, 'nrow': n, 'ncol': c, 'size': list(s['size']),
                           'elevation': elevation})
        offsets = [(0.0, 0.0, 0.0)] if s['type'] == 'plane' else _tile_offsets(inst, layout, shape_bounds(s))
        for tile, off in enumerate(offsets):
            pos = [v + off[a] for a, v in enumerate(s.get('pos') or [0, 0, 0])]
            geom = {'tag': 'geom', 'name': '%s_tile_%d' % (name, tile)}
            if s['type'] in ('mesh', 'hfield'):
                geom.update(type=s['type'], **{s['type']: name})
            elif s['type'] in _PRIMITIVES:
                geom.update(type=s['type'], size=list(s['size']))
            elif layout['mode'] == 'periodic' or s.get('infinite'):
                geom.update(type='plane', size=[0, 0, 0.05])
            else:
                b = inst['bounds']
                hx, hy = (b[3] - b[0]) / 2, (b[4] - b[1]) / 2
                if not (hx > 0 and hy > 0):
                    _fail('finite plane has empty XY bounds')
                pos = [(b[0] + b[3]) / 2, (b[1] + b[4]) / 2, s['pos'][2] - 0.05]
                geom.update(type='box', size=[hx, hy, 0.05])
            geom['pos'] = pos
            if s.get('quat'):
                geom['quat'] = list(s['quat'])
            geom.update(contact)
            geoms.append(geom)
            if len(geoms) > 25000:
                _fail('scene neighborhood exceeds the collision geometry budget')
    return assets, geoms


def _number(x):
    return str(int(x)) if isinstance(x, int) or (isinstance(x, float) and x.is_integer()) else repr(float(x))


def _attr(v):
    return ' '.join(_number(x) for x in v) if isinstance(v, list) else str(v)


def projection_parts(world_xml):
    """A ``world.xml`` (the training bundle's ``scene_world.xml``) as the instance's three fragments:
    (asset children, static worldbody geoms, entity bodies), each XML text."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(world_xml)
    asset, world = root.find('asset'), root.find('worldbody')
    if root.tag != 'mujoco' or world is None:
        _fail('the scene world is not a MuJoCo world')
    if any(el.tag not in ('geom', 'body') for el in world):
        _fail('the scene world holds an element the projection never writes')
    text = lambda els: '\n'.join(ET.tostring(el, encoding='unicode').strip() for el in els)
    return (text(asset) if asset is not None else '', text([el for el in world if el.tag == 'geom']),
            text([el for el in world if el.tag == 'body']))


def compose_model(model_path, inst, out_path, extra_worldbody_xml='', world=None):
    """Write ``out_path``: the robot MJCF with the scene's assets and geoms, its own ground planes removed.

    The scene owns the ground (the browser builds the same model with noDefaultFloor). ``extra_worldbody_xml`` is
    appended to the worldbody as the page's ``extraWorldbodyXml`` is (the obstacle pool's mocap bodies). An authored
    scene is its projection: ``world`` (the fragments of the bundle's verified world.xml) or the v2 instance's own;
    its free bodies close the worldbody as js/sim/menagerie_model.mjs ``extraBodiesXml`` does. Returns how many
    worldbody planes were removed.
    """
    import xml.etree.ElementTree as ET
    if world is None and inst is not None and inst.get('schema') == SCENE_SCHEMA_V2:
        validate_instance(inst)
        world = (inst['mjcf']['asset'], inst['mjcf']['worldbody'], inst['mjcf']['bodies'])
    tree = ET.parse(str(model_path))
    root = tree.getroot()
    worldbody = root.find('worldbody')
    if worldbody is None:
        _fail('the robot model has no worldbody')
    planes = [g for g in worldbody.findall('geom') if g.get('type') == 'plane']
    for g in planes:
        worldbody.remove(g)
    asset = root.find('asset')
    fragment = lambda xml: list(ET.fromstring('<extra>' + xml + '</extra>')) if xml else []
    if world is not None:
        assets, geoms, bodies = (fragment(x) for x in world)
        if asset is None and assets:
            asset = ET.SubElement(root, 'asset')
        for el in assets:
            asset.append(el)
        for el in geoms:
            worldbody.append(el)
    else:
        assets, geoms = scene_geoms(inst)
        bodies = []
        if asset is None and assets:
            asset = ET.SubElement(root, 'asset')
        for a in assets:
            ET.SubElement(asset, a['tag'], {k: _attr(v) for k, v in a.items() if k != 'tag'})
        for g in geoms:
            ET.SubElement(worldbody, 'geom', {k: _attr(v) for k, v in g.items() if k != 'tag'})
    for el in fragment(extra_worldbody_xml) + bodies:
        worldbody.append(el)
    tree.write(str(out_path), encoding='utf-8', xml_declaration=False)
    return len(planes)


def place_entities(mujoco, m, d, entities):
    """js scene_runtime ``placeSceneEntities``: every scene free body back at its authored pose (qpos0), at rest.

    A robot keyframe is shorter than the composed model and MuJoCo fills the rest with zeros: without this every
    scene body would start at the world origin. Returns the body ids."""
    out = []
    for e in entities:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, e['body'])
        j = int(m.body_jntadr[b]) if b >= 0 else -1
        if j < 0 or int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE):
            _fail('scene entity %s has no free body in the model' % e.get('name'))
        qa, va = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
        d.qpos[qa:qa + 7] = m.qpos0[qa:qa + 7]
        d.qvel[va:va + 6] = 0
        out.append(int(b))
    return out


def start_pose(qpos, rows):
    """js scene_runtime ``sceneStartPose`` on a root (x, y, z, qw, qx, qy, qz): the first spawn sample, its surface
    and clearance under the robot's own height, turned to its yaw (scene_spawn_reset's placement, no random draw)."""
    row = rows[0]
    cw, sz = math.cos(row[3] / 2), math.sin(row[3] / 2)
    w, x, y, z = (float(v) for v in qpos[3:7])
    qpos[0] = float(qpos[0]) + row[0]
    qpos[1] = float(qpos[1]) + row[1]
    qpos[2] = float(qpos[2]) + row[2] + row[5]
    qpos[3:7] = [cw * w - sz * z, cw * x - sz * y, cw * y + sz * x, cw * z + sz * w]
    return qpos


def load_instance(path):
    return validate_instance(json.loads(Path(path).read_text(encoding='utf-8')))


# ---------------------------------------------------------------- recorded height scanner (env.yaml)
def load_recorded_env(text):
    """env.yaml with Python tags read as inert data (tuples as lists), never executed."""
    import yaml

    class _Loader(yaml.SafeLoader):
        pass

    tag = 'tag:yaml.org,2002:python/'
    _Loader.add_constructor(tag + 'tuple', lambda loader, node: loader.construct_sequence(node))
    _Loader.add_multi_constructor(tag, lambda loader, suffix, node: {'recorded_python_tag': tag + suffix})
    if not isinstance(text, str) or not text.strip() or len(text) > 16_000_000:
        _fail('recorded env.yaml is missing or exceeds 16 MB')
    env = yaml.load(text, Loader=_Loader)  # noqa: S506 -- SafeLoader subclass, tags become data
    if not isinstance(env, dict):
        _fail('env.yaml must be a mapping')
    return env


def _record(value, name):
    if not isinstance(value, dict) or 'recorded_python_tag' in value:
        _fail(name + ' must be recorded plain data')
    return value


def parse_height_scanner(env, term):
    """js parseRecordedScene + validateScanner: the recorded grid scanner behind deploy ``height_scan``."""
    obs = _record(((env.get('observations') or {}).get('policy') or {}).get('height_scan'), 'observations.policy.height_scan')
    if not str(obs.get('func') or '').endswith(':height_scan'):
        _fail('recorded observation is not the IsaacLab height_scan function')
    params = _record(obs.get('params'), 'height_scan.params')
    sensor_name = _record(params.get('sensor_cfg'), 'height_scan.params.sensor_cfg').get('name')
    if not isinstance(sensor_name, str) or not sensor_name:
        _fail('height_scan sensor name is missing')
    scene = env.get('scene') or {}
    sensor = _record(scene.get(sensor_name), 'scene.' + sensor_name)
    pattern = _record(sensor.get('pattern_cfg'), 'scanner.pattern_cfg')
    if not str(pattern.get('func') or '').endswith(':grid_pattern'):
        _fail('recorded scanner does not use IsaacLab grid_pattern')
    offset = _record(sensor.get('offset'), 'scanner.offset')
    robot_path = (scene.get('robot') or {}).get('prim_path')
    prim = sensor.get('prim_path')
    if not isinstance(robot_path, str) or not isinstance(prim, str) or not (prim == robot_path or prim.startswith(robot_path + '/')):
        _fail('scanner must be attached to a recorded robot rigid body')
    body = prim[len(robot_path):].lstrip('/')
    cfg = {'body_name': body.split('/')[-1] if body else None,
           'size': _numbers(pattern.get('size'), 2, 'grid size'), 'resolution': pattern.get('resolution'),
           'ordering': pattern.get('ordering'), 'direction': _numbers(pattern.get('direction'), 3, 'ray direction'),
           'ray_alignment': sensor.get('ray_alignment'), 'offset_pos': _numbers(offset.get('pos'), 3, 'ray offset position'),
           'offset_quat': _numbers(offset.get('rot'), 4, 'ray offset quaternion'), 'max_distance': sensor.get('max_distance'),
           'observation_offset': params.get('offset')}
    fin = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if cfg['ray_alignment'] not in ('yaw', 'world'):
        _fail('only recorded yaw/world aligned downward scanners are supported')
    if any(v < 0 for v in cfg['size']) or not (fin(cfg['resolution']) and cfg['resolution'] > 0):
        _fail('grid size/resolution is invalid')
    if cfg['ordering'] not in ('xy', 'yx'):
        _fail('grid ordering is not recorded as xy or yx')
    if abs(math.sqrt(sum(v * v for v in cfg['offset_quat'])) - 1) > 1e-5:
        _fail('ray offset quaternion must be normalized')
    d = _rotate(cfg['offset_quat'], cfg['direction'])
    if abs(d[0]) > 1e-7 or abs(d[1]) > 1e-7 or abs(d[2] + 1) > 1e-7:
        _fail('scanner rays must point vertically downward')
    if not (fin(cfg['max_distance']) and cfg['max_distance'] > 0) or not fin(cfg['observation_offset']):
        _fail('ray max_distance / observation offset is missing')
    nx = math.ceil((cfg['size'][0] + 1e-9) / cfg['resolution'])
    ny = math.ceil((cfg['size'][1] + 1e-9) / cfg['resolution'])
    if nx < 1 or ny < 1 or nx * ny > 100_000:
        _fail('recorded scan grid exceeds the ray budget')
    if nx * ny != term.get('dim'):
        _fail('recorded grid ray count disagrees with deploy height_scan.dim')
    cfg['counts'] = (nx, ny)
    return cfg


class TerrainSampler:
    """js/sim/scene_runtime.mjs ``sampleHeight``: the highest terrain surface below a downward ray, or None.

    Planes and primitives from the collision list, triangles from ``meshes`` (minus collision:false /
    height_scan:false), periodic copies included, through the same uniform-grid index.
    """

    def __init__(self, inst):
        import numpy as np
        self._np, self.inst = np, validate_instance(inst)
        self.mode, self.period, self.width, self.height = boundary(inst)
        b = inst['bounds']
        count = sum(len(m['faces']) // 3 for m in inst['meshes'])
        self.grid = max(1, min(128, math.ceil(math.sqrt(count / 8))))
        self.dx, self.dy = max(1e-9, b[3] - b[0]), max(1e-9, b[4] - b[1])
        tris = []
        for mesh in inst['meshes']:
            if mesh.get('collision') is False or mesh.get('height_scan') is False:
                continue
            v = np.asarray(mesh['vertices'], dtype=np.float64).reshape(-1, 3)
            tris.append(v[np.asarray(mesh['faces'], dtype=np.int64).reshape(-1, 3)])
        tri = np.concatenate(tris) if tris else np.zeros((0, 3, 3))
        a, bb, c = tri[:, 0], tri[:, 1], tri[:, 2]
        den = (bb[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - bb[:, 0]) * (a[:, 1] - c[:, 1])
        keep = np.abs(den) >= 1e-15
        self.tri, self.den = tri[keep], den[keep]
        cells = {}
        for k, t in enumerate(self.tri):
            x0, x1 = self._cx(t[:, 0].min()), self._cx(t[:, 0].max())
            y0, y1 = self._cy(t[:, 1].min()), self._cy(t[:, 1].max())
            for y in range(y0, y1 + 1):
                for x in range(x0, x1 + 1):
                    cells.setdefault(y * self.grid + x, []).append(k)
        self.cells = {key: np.asarray(v, dtype=np.int64) for key, v in cells.items()}

    def _cx(self, x):
        b = self.inst['bounds']
        return max(0, min(self.grid - 1, math.floor((x - b[0]) / self.dx * self.grid)))

    def _cy(self, y):
        b = self.inst['bounds']
        return max(0, min(self.grid - 1, math.floor((y - b[1]) / self.dy * self.grid)))

    def sample(self, x, y, top=math.inf):
        if not (math.isfinite(x) and math.isfinite(y)) or not (math.isfinite(top) or top == math.inf):
            _fail('invalid terrain ray')
        (sx, sy), _ = rebase(self.inst, x, y)
        x, y = x - sx, y - sy
        if self.mode == 'finite':
            return self._cell(x, y, top)
        b, w, h = self.inst['bounds'], self.width, self.height
        x0, x1 = math.ceil((x - b[3]) / w), math.floor((x - b[0]) / w)
        y0, y1 = math.ceil((y - b[4]) / h), math.floor((y - b[1]) / h)
        if (x1 - x0 + 1) * (y1 - y0 + 1) > 121:
            _fail('scene surface overlaps too many periodic cells')
        best = None
        for iy in range(y0, y1 + 1):
            for ix in range(x0, x1 + 1):
                hit = self._cell(x - ix * w, y - iy * h, top)
                if hit is not None and (best is None or hit > best):
                    best = hit
        return best

    def _cell(self, x, y, top):
        b = self.inst['bounds']
        best = -math.inf
        inside = b[0] <= x <= b[3] and b[1] <= y <= b[4]
        for s in self.inst['collision']:
            if s['type'] == 'plane' and (inside or s.get('infinite')):
                q = s.get('quat') or [1, 0, 0, 0]
                n = (2 * (q[1] * q[3] + q[0] * q[2]), 2 * (q[2] * q[3] - q[0] * q[1]), 1 - 2 * (q[1] ** 2 + q[2] ** 2))
                if abs(n[2]) > 1e-12:
                    z = s['pos'][2] - (n[0] * (x - s['pos'][0]) + n[1] * (y - s['pos'][1])) / n[2]
                    if z <= top:
                        best = max(best, z)
            elif s['type'] in _PRIMITIVES:
                z = primitive_height(s, x, y, top)
                if z is not None:
                    best = max(best, z)
        if inside:
            ids = self.cells.get(self._cy(y) * self.grid + self._cx(x))
            if ids is not None and len(ids):
                t, den = self.tri[ids], self.den[ids]
                a, bb, c = t[:, 0], t[:, 1], t[:, 2]
                u = ((bb[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - bb[:, 0]) * (y - c[:, 1])) / den
                w = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / den
                z = u * a[:, 2] + w * bb[:, 2] + (1 - u - w) * c[:, 2]
                z = z[(u >= -1e-9) & (w >= -1e-9) & (u + w <= 1 + 1e-9) & (z <= top + 1e-9)]
                if len(z):
                    best = max(best, float(z.max()))
        return None if best == -math.inf else best


def primitive_height(s, x, y, ray_top):
    """js primitiveHeight: first hit of a downward ray on a box / sphere / ellipsoid / cylinder / capsule, as a height."""
    top = ray_top if math.isfinite(ray_top) else shape_bounds(s)[5] + 1
    q = s.get('quat') or [1, 0, 0, 0]
    inv = (q[0], -q[1], -q[2], -q[3])
    p = _rotate(inv, (x - s['pos'][0], y - s['pos'][1], top - s['pos'][2]))
    d = _rotate(inv, (0, 0, -1))
    hits, r = [], s['size'][0]
    half = s['size'][1] if len(s['size']) > 1 else 0

    def roots(a, b, c, accept):
        disc = b * b - 4 * a * c
        if a < 1e-20 or disc < 0:
            return
        for t in ((-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a)):
            if t >= -1e-9 and accept(t):
                hits.append(max(0.0, t))

    def sphere(z, accept):
        v = (p[0], p[1], p[2] - z)
        roots(1, 2 * sum(n * d[i] for i, n in enumerate(v)), sum(n * n for n in v) - r * r, accept)

    if s['type'] == 'ellipsoid':
        sz = s['size']
        u, e = [p[i] / sz[i] for i in range(3)], [d[i] / sz[i] for i in range(3)]
        roots(sum(v * v for v in e), 2 * sum(u[i] * e[i] for i in range(3)), sum(v * v for v in u) - 1, lambda t: True)
    elif s['type'] == 'box':
        near, far = -math.inf, math.inf
        for i in range(3):
            if abs(d[i]) < 1e-12:
                if abs(p[i]) > s['size'][i]:
                    return None
                continue
            a, b = (-s['size'][i] - p[i]) / d[i], (s['size'][i] - p[i]) / d[i]
            near, far = max(near, min(a, b)), min(far, max(a, b))
        if far < max(0, near):
            return None
        hits.append(near if near >= 0 else far)
    elif s['type'] == 'sphere':
        sphere(0, lambda t: True)
    else:
        roots(d[0] ** 2 + d[1] ** 2, 2 * (p[0] * d[0] + p[1] * d[1]), p[0] ** 2 + p[1] ** 2 - r * r,
              lambda t: abs(p[2] + t * d[2]) <= half + 1e-9)
        for sign in (-1, 1):
            if s['type'] == 'capsule':
                sphere(sign * half, lambda t, sg=sign: sg * (p[2] + t * d[2]) >= half - 1e-9)
            elif abs(d[2]) > 1e-12:
                t = (sign * half - p[2]) / d[2]
                if t >= 0 and (p[0] + t * d[0]) ** 2 + (p[1] + t * d[1]) ** 2 <= r * r + 1e-9:
                    hits.append(t)
    return top - min(hits) if hits else None


class HeightScanner:
    """js createHeightScanner over the review's state: the recorded grid, yaw-aligned, onto the terrain sampler."""

    def __init__(self, sampler, cfg):
        self.sampler, self.cfg = sampler, cfg
        nx, ny = cfg['counts']
        res, (sx, sy), off = cfg['resolution'], cfg['size'], cfg['offset_pos']
        pt = lambda ix, iy: (-sx / 2 + ix * res + off[0], -sy / 2 + iy * res + off[1], off[2])
        if cfg['ordering'] == 'xy':
            self.points = [pt(ix, iy) for iy in range(ny) for ix in range(nx)]
        else:
            self.points = [pt(ix, iy) for ix in range(nx) for iy in range(ny)]

    def sample(self, pos, quat):
        """``pos`` and ``quat`` (w,x,y,z) of the recorded body in the world; float32 like the page."""
        import numpy as np
        q = [float(v) for v in quat]
        if abs(math.sqrt(sum(v * v for v in q)) - 1) > 1e-4:
            _fail('body world quaternion is not normalized')
        yaw = math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] ** 2 + q[3] ** 2)) if self.cfg['ray_alignment'] == 'yaw' else 0.0
        c, s = math.cos(yaw), math.sin(yaw)
        px, py, pz = (float(v) for v in pos)
        out = np.empty(len(self.points), dtype=np.float32)
        for i, (x, y, z) in enumerate(self.points):
            top = pz + z
            h = self.sampler.sample(px + c * x - s * y, py + s * x + c * y, top)
            if h is None or top - h > self.cfg['max_distance']:
                out[i] = -np.inf
            else:
                if not math.isfinite(h) or h > top + 1e-7:
                    _fail('terrain sampler returned an invalid ray hit')
                out[i] = pz - h - self.cfg['observation_offset']
        return out
