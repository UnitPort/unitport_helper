# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0
"""Mimic (DeepMimic): the reference timeline, its start event, tracking rewards, observations and terminations.

One implementation read by the reset event, the five tracking rewards, the reference observations, the two
terminations and the evaluator (new_task_design.md §R.12). The tracking math follows MimicKit's DeepMimic
environment (Apache-2.0, ``mimickit/envs/deepmimic_env.py``):

* five terms ``exp(-scale * error)``: joint pose, joint velocity, root pose (position + 0.1 x rotation angle),
  root velocity (linear + 0.1 x angular) and key body position measured relative to the root;
* the root is tracked in the world when ``track_root = target observations and global observations``, else
  each side is expressed in its own heading frame and only the root height is compared;
* reference state initialization draws the start time uniformly along the timeline.

The timeline is built once, at the first reset of every environment: each clip the launch delivered is loaded,
its columns are mapped to the robot's joints through the compiler-frozen motion address map, it is resampled to
the control period, the playback is assembled (once / once then return to the idle pose / loop), and every body
pose is read back from the engine after writing each frame's state (one forward-kinematics implementation: the
engine's own). Loading, resampling and the replay are shared with BeyondMimic (``reference_clips.py``).

Motion Signals (project_upgrade_design.md §20.4, D22) may switch an env's clip in the middle of its episode
(``clip_signals``): the reference is re-anchored onto where it stood (the loop's cycle offset included) and cross-faded
from it, and ``k`` restarts at the new clip's first frame. The switch must be observable, so the compositions that
track one clip without telling the policy which (Single clip, Best match) refuse signals that pass more than one clip.
Completion then reads "the episode reached the end of the clip it ended on without leaving the reference". Without
``spec['signals']`` nothing of it runs.
Quaternions are (x, y, z, w) throughout; ``il_compat`` converts at every simulator read and write.
"""

from __future__ import annotations

import math

from .reference_clips import (angular_velocity, clip_loader, forward_rates, heading_quat, number as _number,  # noqa: F401
                              quat_angle, quat_conj, quat_mul, quat_rotate, replay_bodies, resample, slerp, t as _t)
from . import reference_clips as _clips
from . import clip_signals as _signals
from application.training.isaac_lab import il_compat as _ilc

TERMS = ('joint_pose', 'joint_velocity', 'root_pose', 'root_velocity', 'key_body_position')
COMPOSITIONS = ('single', 'sampled', 'max_reward', 'skill_selector')
PLAYBACKS = ('once', 'loop')
ON_END = ('end', 'return_default')
KEY_BODIES = ('end_effectors', 'all')
#: Clip formats with a root position and rotation per frame (q-only ``unitport_npy`` cannot be tracked); the Method
#: descriptor's ``requires_resources[].formats`` is the authority the compile reads, this is the runtime's own check.
FORMATS = ('amp_legged_gym', 'lafan_unitree_g1', 'loco_mujoco_unitree_h1', 'unitport_motion')
#: The format whose clip travels as its motion.npz alone and is read against the manifest the compiler froze.
PACKAGE_FORMAT = 'unitport_motion'
#: Weight of the rotation (angular) error next to the position (linear) error in the root terms (MimicKit).
ROOT_ROT_SHARE = 0.1
#: Steps between two training telemetry lines of the tracking errors.
REPORT_EVERY = 240
#: The env attribute holding the one MimicState (built by the start event at the first reset).
STATE_ATTR = '_unitport_mimic'
#: The issue a policy that leaves a joint of the imitating robot undriven is refused with.
PARTIAL_JOINTS = 'mimic_policy_joints_partial'
#: Where the compiler writes the key bodies it resolved into every Mimic term's settings: the target observation sizes
#: its rows from it before the start event built the reference, and the start event tracks those bodies.
KEY_BODIES_RESOLVED = 'key_bodies_resolved'
#: How the env-local reference fields re-anchor and fade after a clip switch (clip_signals.Reanchor).
REFERENCE_LAYOUT = {'root_pos': 'pos', 'root_quat': 'quat', 'lin_vel': 'vec', 'ang_vel': 'vec', 'joint_pos': 'plain',
                    'joint_vel': 'plain', 'key_pos': 'pos'}
#: Compositions whose policy cannot tell which clip it tracks: a Motion Signals switch between clips is unobservable.
BLIND_COMPOSITIONS = ('single', 'max_reward')
#: The reference the policy was trained against, written next to the run's checkpoints (the deploy bundle carries it).
TIMELINE_FILE = 'reference_timeline.npz'
#: Every array the timeline file holds (new_task_design.md §R.15.2 item 6).
TIMELINE_FIELDS = ('root_pos', 'root_quat', 'lin_vel', 'ang_vel', 'joint_pos', 'joint_vel', 'key_pos', 'clip_len', 'length',
                   'period', 'cycle_delta', 'dt', 'key_body_names', 'joint_names', 'playback', 'on_end', 'composition')


def validate_spec(spec):
    """The compiled Mimic settings, checked where they are produced and again where they are consumed."""
    if not isinstance(spec, dict):
        raise ValueError('Mimic settings must be an object')
    clips = spec.get('clips')
    if not isinstance(clips, list) or not clips:
        raise ValueError('Mimic needs at least one reference clip')
    for clip in clips:
        if not isinstance(clip, dict) or clip.get('format_id') not in FORMATS:
            raise ValueError('Mimic clip format must carry a root position and rotation: ' + str((clip or {}).get('format_id')))
        if not isinstance(clip.get('sha256'), str) or len(clip['sha256']) != 64:
            raise ValueError('Mimic clip needs its content digest')
        if 'manifest' in clip and (clip['format_id'] == PACKAGE_FORMAT) != isinstance(clip['manifest'], dict):
            raise ValueError('Mimic MotionPackage clip needs its frozen manifest, and only a package carries one')
        rng = clip.get('range')
        if rng is not None and not (isinstance(rng, list) and len(rng) == 2 and all(isinstance(v, int) for v in rng) and 0 <= rng[0] < rng[1]):
            raise ValueError('Mimic clip range must be an ordered pair of frame indices')
    composition = spec.get('composition')
    if composition not in COMPOSITIONS:
        raise ValueError('Unknown Mimic clip composition: ' + str(composition))
    if (composition == 'single') != (len(clips) == 1):
        raise ValueError('mimic_composition_clip_count')
    obs = spec.get('obs') or {}
    if not all(isinstance(obs.get(k), bool) for k in ('target', 'global', 'phase')):
        raise ValueError('Mimic observation switches must be booleans')
    steps = obs.get('steps')
    if obs['target'] and (not isinstance(steps, list) or not steps or not all(isinstance(s, int) and not isinstance(s, bool) and s >= 1 for s in steps)
                          or len(set(steps)) != len(steps)):
        raise ValueError('Mimic target window must list distinct positive control steps')
    if obs['phase'] and not (isinstance(obs.get('octaves'), int) and 1 <= obs['octaves'] <= 8):
        raise ValueError('Mimic phase encoding needs 1 to 8 octaves')
    if composition == 'sampled' and not obs['target']:
        raise ValueError('mimic_composition_needs_target_obs')
    if composition == 'max_reward' and (obs['target'] or not obs['phase']):
        raise ValueError('mimic_composition_obs_conflict')
    if spec.get('playback') not in PLAYBACKS:
        raise ValueError('Mimic playback must be once or loop')
    if spec['playback'] == 'once' and spec.get('on_end') not in ON_END:
        raise ValueError('Mimic once playback needs its end behaviour')
    if spec.get('on_end') == 'return_default' and not (_number(spec.get('return_s')) and 0.0 < spec['return_s'] <= 10.0):
        raise ValueError('Mimic return time must be a positive number of seconds')
    for key in ('weights', 'scales'):
        table = spec.get(key)
        if not isinstance(table, dict) or set(table) != set(TERMS) or not all(_number(v) and v >= 0 for v in table.values()):
            raise ValueError('Mimic ' + key + ' must give every tracking term a finite non-negative number')
    if not (_number(spec.get('pose_deviation')) and spec['pose_deviation'] > 0):
        raise ValueError('Mimic pose deviation limit must be positive')
    if not (_number(spec.get('stand_height')) and spec['stand_height'] > 0):
        raise ValueError('Mimic needs the Robot node standing height')
    if spec.get('key_bodies') not in KEY_BODIES or not isinstance(spec.get('random_start'), bool):
        raise ValueError('Mimic key bodies and random start are required')
    resolved = spec.get(KEY_BODIES_RESOLVED)
    if resolved is not None and not (isinstance(resolved, list) and resolved and len(set(resolved)) == len(resolved)
                                     and all(isinstance(name, str) and name for name in resolved)):
        raise ValueError('Mimic resolved key bodies must list distinct body names')
    if _signals.SPEC_KEY in spec:
        signals = _signals.validate_signals(spec[_signals.SPEC_KEY], len(clips))
        used = _signals.clips_used(signals)
        if composition in BLIND_COMPOSITIONS and len(used) > 1:
            raise ValueError(f'msig_switch_unobservable: {composition} tracks one clip at a time, so the policy cannot '
                             f'tell which of the {len(used)} clips Motion Signals passes')
        if _signals.needs_idle(signals) and idle_blind(spec):
            raise ValueError(f'msig_idle_unobservable: {composition} cannot show the policy when the reference goes to the '
                             'idle pose; turn on target observations (Best match: choose another composition) or turn '
                             'Homing and Idle ends off')
    return spec


def idle_blind(spec):
    """A composition whose policy cannot see the reference go to the idle pose: Best match scores every clip at one
    phase (there is no idle clip to score), a single clip without target observations reads only its phase."""
    composition = spec.get('composition')
    return composition == 'max_reward' or (composition == 'single' and not (spec.get('obs') or {}).get('target'))


def key_bodies(spec, key_body_names=None):
    """The key bodies the reference tracks: the compiler-resolved list in the settings, else the start event's (None
    tracks every body but the root). Both given and different is refused: the observation width reads the first."""
    resolved = spec.get(KEY_BODIES_RESOLVED)
    if resolved is None:
        return None if key_body_names is None else list(key_body_names)
    if key_body_names is not None and list(key_body_names) != list(resolved):
        raise ValueError('Mimic key bodies differ between the start event and the compiled settings')
    return list(resolved)


def key_body_count(env, spec, asset_name='robot'):
    """How many key bodies the target observation carries, known before the reference exists: the resolved list, or
    every body but the root when the setting is All bodies."""
    resolved = spec.get(KEY_BODIES_RESOLVED)
    if resolved is not None:
        return len(resolved)
    if spec.get('key_bodies') == 'all':
        return max(1, len(list(env.scene[asset_name].body_names)) - 1)
    raise ValueError('Mimic end-effector key bodies are not resolved in the compiled settings (' + KEY_BODIES_RESOLVED + ')')


def track_root(spec):
    return bool(spec['obs']['target'] and spec['obs']['global'])


def loop_set(spec):
    """The clip indices played as a loop: every clip when the item loops (no Motion Signals), else those a looping
    Motion passes."""
    signals = spec.get(_signals.SPEC_KEY)
    if signals is None:
        return set(range(len(spec['clips']))) if spec['playback'] == 'loop' else set()
    return _signals.loop_clips(signals)


def check_clip_bytes(spec, clip, name):
    """The check a loaded clip must pass for Mimic; raises with the issue code (§R.12.2 item 4). A looped clip's seam
    is not checked: the timeline closes it (reference_clips.close_loop)."""
    if clip.root_pos is None or clip.root_quat is None or clip.n_frames < 2:
        raise ValueError('mimic_clip_incomplete: ' + name)


# ------------------------------------------------------------------ rotation encoding (x, y, z, w)
def tan_norm(q):
    """6D rotation encoding: the rotated x axis and z axis (MimicKit ``quat_to_tan_norm``)."""
    import torch
    shape = q.shape[:-1] + (3,)
    x = torch.zeros(shape, dtype=q.dtype, device=q.device)
    z = torch.zeros(shape, dtype=q.dtype, device=q.device)
    x[..., 0] = 1.0
    z[..., 2] = 1.0
    return torch.cat((quat_rotate(q, x), quat_rotate(q, z)), dim=-1)


# ------------------------------------------------------------------ launch inputs
def load_clips(spec, joint_names, files=None, sku=None):
    """Each compiled clip as a MotionClip, checked against the launch files by count, format and content digest,
    then for the root channels Mimic needs."""
    return _clips.load_clips(spec['clips'], joint_names, files, sku,
                             check=lambda clip, name: check_clip_bytes(spec, clip, name))


# ------------------------------------------------------------------ the reference timeline
class Timeline:
    """Every clip's assembled playback on the control period, padded to one length: tensors (C, L, ...)."""

    def __init__(self, env, spec, clips, asset, joint_names, key_body_names=None):
        import torch
        validate_spec(spec)
        self.spec = spec
        self.device = env.device
        self.dt = float(env.step_dt)
        self.loop = spec['playback'] == 'loop'
        self.signals = spec.get(_signals.SPEC_KEY)
        self.loops = loop_set(spec)
        default_q = _t(asset.data.default_joint_pos)[0].clone()
        self.num_joints = int(default_q.shape[0])
        if len(joint_names) != len(clips):
            raise ValueError('Mimic needs one joint name list per clip')
        frames = [self._assemble(i, clip, names, asset, default_q) for i, (clip, names) in enumerate(zip(clips, joint_names))]
        # Motion Signals that home or end at idle hold the idle pose as one more track (clip_signals.needs_idle).
        self.idle_clip = None
        if self.signals is not None and _signals.needs_idle(self.signals):
            self.idle_clip = len(frames)
            frames.append(self._idle(default_q))
        self.loop_clip = torch.tensor([i in self.loops for i in range(len(frames))], dtype=torch.bool, device=self.device)
        self.clip_len = torch.tensor([f['clip_len'] for f in frames], device=self.device)
        self.length = torch.tensor([f['root_pos'].shape[0] for f in frames], device=self.device)
        self.period = torch.clamp(self.clip_len - 1, min=1)
        top = int(self.length.max())

        def stack(key):
            return torch.stack([torch.cat((f[key], f[key][-1:].expand(top - f[key].shape[0], *f[key].shape[1:])), 0)
                                for f in frames])
        self.root_pos, self.root_quat = stack('root_pos'), stack('root_quat')
        self.lin_vel, self.ang_vel = stack('lin_vel'), stack('ang_vel')
        self.joint_pos, self.joint_vel = stack('joint_pos'), stack('joint_vel')
        delta = torch.stack([f['root_pos'][int(f['clip_len']) - 1] - f['root_pos'][0] for f in frames])
        delta[:, 2] = 0.0
        self.cycle_delta = delta
        names = list(asset.body_names)
        if key_body_names:
            ids, found = asset.find_bodies(list(key_body_names), preserve_order=True)
            if list(found) != list(key_body_names):
                raise ValueError('Mimic key bodies are absent on the robot: ' + ', '.join(sorted(set(key_body_names) - set(found))))
            self.key_ids = list(ids)
        else:
            self.key_ids = list(range(1, len(names))) or [0]
        self.body_pos, self.body_quat = self._replay(env, asset)

    def _returns(self):
        """The item-level return to idle appended after every clip: only without Motion Signals (with them a Motion
        that ends at idle switches to the idle track)."""
        return self.signals is None and self.spec['playback'] == 'once' and self.spec['on_end'] == 'return_default'

    def _assemble(self, index, clip, names, asset, default_q):
        import torch
        dev = self.device
        joint_ids, found = asset.find_joints(list(names), preserve_order=True)
        if list(found) != list(names):
            raise ValueError('Mimic clip joints are absent on the robot: ' + ', '.join(sorted(set(names) - set(found))))
        root_pos, root_quat, joint = resample(clip, joint_ids, default_q, self.dt, dev)
        if index in self.loops:
            root_pos, root_quat, joint = _clips.close_loop(root_pos, root_quat, joint, self.dt,
                                                           self.spec['clips'][index].get('name') or f'clip {index + 1}')
        clip_len = int(root_pos.shape[0])
        if self._returns():
            steps = max(1, int(round(float(self.spec['return_s']) / self.dt)))
            w = (torch.arange(1, steps + 2, device=dev, dtype=torch.float32) / steps).clamp(max=1.0).unsqueeze(-1)
            last_p, last_q, last_j = root_pos[-1], root_quat[-1], joint[-1]
            goal_p = last_p.clone()
            goal_p[2] = float(self.spec['stand_height'])
            goal_q = heading_quat(last_q)
            root_pos = torch.cat((root_pos, last_p * (1 - w) + goal_p * w), 0)
            root_quat = torch.cat((root_quat, slerp(last_q.expand(w.shape[0], 4), goal_q.expand(w.shape[0], 4), w)), 0)
            joint = torch.cat((joint, last_j * (1 - w) + default_q * w), 0)
        lin, ang, jvel = self._velocities(root_pos, root_quat, joint, index in self.loops)
        return dict(root_pos=root_pos, root_quat=root_quat, joint_pos=joint, joint_vel=jvel, lin_vel=lin, ang_vel=ang,
                    clip_len=clip_len)

    def _idle(self, default_q):
        """The idle track: the default joint angles at the Robot node standing height, level, at rest, held IDLE_S."""
        import torch
        dev = self.device
        n = max(2, int(round(_signals.IDLE_S / self.dt)) + 1)
        root_pos = torch.zeros((n, 3), device=dev)
        root_pos[:, 2] = float(self.spec['stand_height'])
        root_quat = torch.zeros((n, 4), device=dev)
        root_quat[:, 3] = 1.0
        joint = default_q.unsqueeze(0).expand(n, -1).clone()
        return dict(root_pos=root_pos, root_quat=root_quat, joint_pos=joint, joint_vel=torch.zeros_like(joint),
                    lin_vel=torch.zeros((n, 3), device=dev), ang_vel=torch.zeros((n, 3), device=dev), clip_len=n)

    def _velocities(self, root_pos, root_quat, joint, loop):
        """Forward differences on the control period. The last frame of a loop is its first frame again, so it
        copies frame 0; a clip played once holds its last rate, and the idle hold after a return is at rest."""
        lin, ang, jvel = forward_rates(root_pos, root_quat, joint, self.dt)
        if loop:
            lin[-1], ang[-1], jvel[-1] = lin[0], ang[0], jvel[0]
        elif self._returns():
            lin[-1], ang[-1], jvel[-1] = 0.0, 0.0, 0.0
        return lin, ang, jvel

    def _replay(self, env, asset):
        """Every frame's body poses, read back from the engine after writing that frame's state (needs all envs)."""
        clips, top = self.root_pos.shape[0], self.root_pos.shape[1]
        body_pos, body_quat = replay_bodies(env, asset, self.root_pos.reshape(-1, 3), self.root_quat.reshape(-1, 4),
                                            self.joint_pos.reshape(-1, self.num_joints))
        n_body = body_pos.shape[1]
        return body_pos.reshape(clips, top, n_body, 3), body_quat.reshape(clips, top, n_body, 4)

    # -------------------------------------------------------------- lookup
    def looping(self, clip, loop=None):
        """Whether each env plays its clip as a loop: the playing Motion's own flag when given, else the clip's."""
        return self.loop_clip[clip] if loop is None else loop

    def index(self, clip, k, loop=None):
        """(frame, completed cycles) of absolute control step ``k`` on ``clip`` (long tensors); ``loop`` = each env's
        playing Motion loops (None: the clip's own playback)."""
        import torch
        loop = self.looping(clip, loop)
        period = self.period[clip]
        held = torch.minimum(k, self.length[clip] - 1)
        return (torch.where(loop, k % period, held),
                torch.where(loop, torch.div(k, period, rounding_mode='floor'), torch.zeros_like(k)))

    def mapped(self, src, k, dst):
        """Frame of ``dst`` at the phase ``k`` has on ``src`` (best-match composition)."""
        import torch
        if self.loop:
            ps, pd = self.period[src], self.period[dst]
            frame = torch.round((k % ps).float() / ps.float() * pd.float()).long() % pd
            return frame, torch.div(k, ps, rounding_mode='floor')
        ts, td = self.clip_len[src], self.clip_len[dst]
        inside = k <= ts - 1
        scaled = torch.round(k.float() / (ts - 1).clamp(min=1).float() * (td - 1).float()).long()
        frame = torch.where(inside, scaled, td - 1 + (k - (ts - 1)))
        return torch.minimum(frame, self.length[dst] - 1), torch.zeros_like(k)

    def target(self, clip, frame, cycles, origin):
        """Reference state at (clip, frame) for each env, in the simulator's world (``origin`` = env origins)."""
        offset = self.cycle_delta[clip] * cycles.unsqueeze(-1).float()
        shift = (origin + offset).unsqueeze(1)
        return dict(root_pos=self.root_pos[clip, frame] + origin + offset, root_quat=self.root_quat[clip, frame],
                    lin_vel=self.lin_vel[clip, frame], ang_vel=self.ang_vel[clip, frame],
                    joint_pos=self.joint_pos[clip, frame], joint_vel=self.joint_vel[clip, frame],
                    key_pos=self.body_pos[clip, frame][:, self.key_ids] + shift)

    def phase(self, clip, k, loop=None):
        """0..1 progress through the clip (a loop wraps; the return to idle reads 1)."""
        import torch
        loop = self.looping(clip, loop)
        wrapped = (k % self.period[clip]).float() / self.period[clip].float()
        return torch.where(loop, wrapped, torch.clamp(k.float() / (self.clip_len[clip] - 1).clamp(min=1).float(), max=1.0))


class MimicState:
    """Per-env episode state shared by the start event, the rewards, the observations, the terminations and EVAL."""

    def __init__(self, env, spec, asset_name='robot', key_body_names=None, clip_joint_names=None, clips=None):
        import torch
        self.spec = validate_spec(spec)
        self.asset_name = asset_name
        asset = env.scene[asset_name]
        if not isinstance(clip_joint_names, list) or len(clip_joint_names) != len(spec['clips']):
            raise ValueError('Mimic needs the compiler-frozen joint names of every clip')
        clips = clips if clips is not None else load_clips(spec, clip_joint_names)
        self.timeline = Timeline(env, spec, clips, asset, clip_joint_names, key_bodies(spec, key_body_names))
        n = env.num_envs
        self.clip = torch.zeros(n, dtype=torch.long, device=env.device)
        self.start = torch.zeros(n, dtype=torch.long, device=env.device)
        self.weights = torch.ones(len(spec['clips']), device=env.device)
        self.track_root = track_root(spec)
        self.cached_step = -1
        self.best = None
        self.err_sum = torch.zeros(n, device=env.device)
        self.err_count = torch.zeros(n, device=env.device)
        self.deviated = torch.zeros(n, dtype=torch.bool, device=env.device)
        self.finished = 0.0
        self.completed = 0.0
        self.error_total = 0.0
        self.error_n = 0.0
        self.reported_at = 0
        self.switch_total = 0.0
        self.director = self.anchor = self.signal_reader = None
        self.ticked_step = -1
        signals = spec.get(_signals.SPEC_KEY)
        if signals is not None:
            self.director = _signals.ClipDirector(signals, n, env.device, self.timeline.dt, len(spec['clips']),
                                                  generator=_signals.practice_generator(env, env.device))
            self.anchor = _signals.Reanchor(n, env.device, REFERENCE_LAYOUT, ('root_pos', 'root_quat'))
            self.signal_reader = _signals.SignalReader(self.director.scan, asset_name)
        self.timeline_path = write_timeline(env, self.timeline, spec, asset_name)

    def k(self, env, ids=None, ahead=0):
        import torch
        buf = _t(env.episode_length_buf).long()
        k = self.start + buf + int(ahead)
        return k if ids is None else k[ids]

    def loop_mask(self):
        """Envs whose playing Motion loops (None without Motion Signals: the clip's own playback)."""
        return None if self.director is None else self.director.loop_mask()

    def local(self, env, ahead=0, loop=None):
        """The reference ``ahead`` control steps after the current one relative to each env's origin (the loop's cycle
        offset included), carried and faded by a clip switch (no tick)."""
        import torch
        k = self.k(env, ahead=ahead)
        frame, cycles = self.timeline.index(self.clip, k, self.loop_mask() if loop is None else loop)
        out = self.timeline.target(self.clip, frame, cycles, torch.zeros_like(_t(env.scene.env_origins)))
        return out if self.anchor is None else self.anchor.apply(out, k)

    def reference(self, env, ahead=0, clip=None):
        """Reference state for every env, ``ahead`` control steps after the current one."""
        if clip is None or clip is self.clip:
            self.tick(env)
            out = self.local(env, ahead)
            origin = _t(env.scene.env_origins)
            out['root_pos'] = out['root_pos'] + origin
            out['key_pos'] = out['key_pos'] + origin.unsqueeze(1)
            return out
        k = self.k(env, ahead=ahead)
        frame, cycles = self.timeline.mapped(self.clip, k, clip)
        return self.timeline.target(clip, frame, cycles, _t(env.scene.env_origins))

    def ended(self, env):
        """Where the clip each env plays reached its last authored frame (a return to idle comes after it); a looping
        Motion ends at the last frame of every cycle, the idle pose never."""
        import torch
        k = self.k(env)
        done = k >= self.timeline.clip_len[self.clip] - 1
        if self.director is None:
            return done
        period = self.timeline.period[self.clip]
        cycle = (k > 0) & (k % period == 0)  # the last frame, which is the first again
        return torch.where(self.director.loop_mask(), cycle, done) & ~self.director.idle_mask()

    def stopped(self, env):
        """Envs whose Motion, played once, reached the end it stops at (the clip-end termination)."""
        if self.director is None:
            return self.ended(env)
        return self.ended(env) & self.director.stop_mask()

    def tick(self, env):
        """Motion Signals, once per env step at the first state access after physics: every env whose episode has run
        steps the director; an env it switches starts the new clip at its first frame, re-anchored onto the reference it
        leaves and faded from it."""
        if self.director is None:
            return
        import torch
        step = int(getattr(env, 'common_step_counter', 0) or 0)
        if step == self.ticked_step:
            return
        self.ticked_step = step
        buf = _t(env.episode_length_buf).long()
        k = self.k(env)
        ended = self.ended(env)
        loop = self.director.loop_mask()
        idle = self.director.idle_mask()
        phase = torch.where(idle, torch.zeros_like(k, dtype=torch.float32),
                            self.timeline.phase(self.clip, k.clamp_min(0), loop).float())
        played = torch.stack((ended.float(), k.clamp_min(0).float() * self.timeline.dt, phase), dim=1)
        do, clip, blend_s = self.director.tick(self.signal_reader.read(env), played, ended, buf > 0)
        if not bool(do.any()):
            return
        ids = torch.nonzero(do).squeeze(-1)
        snapshot = {key: value[ids] for key, value in self.local(env, loop=loop).items()}
        new = clip[ids]
        self.clip[ids] = new
        self.start[ids] = -buf[ids]
        steps = torch.round(blend_s[ids] / self.timeline.dt).long()
        self.anchor.switch(ids, snapshot, self.timeline.root_pos[new, 0], self.timeline.root_quat[new, 0], steps)
        self.cached_step = -1

    def current(self, env):
        asset = env.scene[self.asset_name]
        data = asset.data
        return dict(root_pos=_t(data.root_pos_w), root_quat=_ilc.root_quat_w(asset), lin_vel=_t(data.root_lin_vel_w),
                    ang_vel=_t(data.root_ang_vel_w), joint_pos=_t(data.joint_pos), joint_vel=_t(data.joint_vel),
                    key_pos=_t(data.body_pos_w)[:, self.timeline.key_ids])

    def errors(self, cur, ref):
        """The five tracking errors (MimicKit ``compute_reward``), one value per env."""
        import torch
        out = {}
        out['joint_pose'] = torch.sum(torch.square(cur['joint_pos'] - ref['joint_pos']), dim=-1)
        out['joint_velocity'] = torch.sum(torch.square(cur['joint_vel'] - ref['joint_vel']), dim=-1)
        if self.track_root:
            pos = torch.sum(torch.square(cur['root_pos'] - ref['root_pos']), dim=-1)
            rot = torch.square(quat_angle(quat_mul(cur['root_quat'], quat_conj(ref['root_quat']))))
            lin = torch.sum(torch.square(cur['lin_vel'] - ref['lin_vel']), dim=-1)
            ang = torch.sum(torch.square(cur['ang_vel'] - ref['ang_vel']), dim=-1)
            rel_c = cur['key_pos'] - cur['root_pos'].unsqueeze(1)
            rel_r = ref['key_pos'] - ref['root_pos'].unsqueeze(1)
        else:
            hc, hr = quat_conj(heading_quat(cur['root_quat'])), quat_conj(heading_quat(ref['root_quat']))
            pos = torch.square(cur['root_pos'][:, 2] - ref['root_pos'][:, 2])
            rot = torch.square(quat_angle(quat_mul(quat_mul(hc, cur['root_quat']), quat_conj(quat_mul(hr, ref['root_quat'])))))
            lin = torch.sum(torch.square(quat_rotate(hc, cur['lin_vel']) - quat_rotate(hr, ref['lin_vel'])), dim=-1)
            ang = torch.sum(torch.square(quat_rotate(hc, cur['ang_vel']) - quat_rotate(hr, ref['ang_vel'])), dim=-1)
            nk = cur['key_pos'].shape[1]
            rel_c = quat_rotate(hc.unsqueeze(1).expand(-1, nk, -1), cur['key_pos'] - cur['root_pos'].unsqueeze(1))
            rel_r = quat_rotate(hr.unsqueeze(1).expand(-1, nk, -1), ref['key_pos'] - ref['root_pos'].unsqueeze(1))
        out['root_pose'] = pos + ROOT_ROT_SHARE * rot
        out['root_velocity'] = lin + ROOT_ROT_SHARE * ang
        out['key_body_position'] = torch.sum(torch.square(rel_c - rel_r), dim=(-1, -2))
        out['_body_pos_error'] = torch.mean(torch.linalg.norm(rel_c - rel_r, dim=-1), dim=-1)
        return out

    def rewards(self, env):
        """The five term rewards for the current step, computed once per step; best match picks the best clip."""
        import torch
        step = int(getattr(env, 'common_step_counter', 0))
        if step == self.cached_step and self.best is not None:
            return self.best
        cur = self.current(env)
        scales, weights = self.spec['scales'], self.spec['weights']
        if self.spec['composition'] == 'max_reward':
            best_total, best = None, None
            for c in range(len(self.spec['clips'])):
                clip = torch.full_like(self.clip, c)
                err = self.errors(cur, self.reference(env, clip=clip))
                terms = {key: torch.exp(-float(scales[key]) * err[key]) for key in TERMS}
                total = sum(float(weights[key]) * terms[key] for key in TERMS)
                if best is None:
                    best_total, best = total, dict(terms, _body_pos_error=err['_body_pos_error'])
                else:
                    pick = total > best_total
                    best_total = torch.where(pick, total, best_total)
                    best = {key: torch.where(pick, value, best[key]) for key, value in
                            dict(terms, _body_pos_error=err['_body_pos_error']).items()}
        else:
            err = self.errors(cur, self.reference(env))
            best = {key: torch.exp(-float(scales[key]) * err[key]) for key in TERMS}
            best['_body_pos_error'] = err['_body_pos_error']
        self.err_sum += best['_body_pos_error']
        self.err_count += 1.0
        self.cached_step, self.best = step, best
        return best

    def tally(self, env, ids, item):
        """Count the episodes ending now and print their completion and body position error now and then."""
        import torch
        if getattr(env, '_unitport_eval', False) or int(getattr(env, 'common_step_counter', 0)) == 0 or int(ids.numel()) == 0:
            return
        k = self.k(env, ids)
        done = (k >= self.timeline.clip_len[self.clip[ids]] - 1) & ~self.deviated[ids]
        self.finished += float(ids.numel())
        self.completed += float(done.float().sum())
        if self.director is not None:
            self.switch_total += float(self.director.switches[ids].sum())
        counted = self.err_count[ids] > 0
        if bool(counted.any()):
            self.error_total += float((self.err_sum[ids][counted] / self.err_count[ids][counted]).sum())
            self.error_n += float(counted.float().sum())
        step = int(env.common_step_counter)
        if step - self.reported_at < REPORT_EVERY or self.finished == 0:
            return
        self.reported_at = step
        parts = [f'{item}.completion=' + format(self.completed / self.finished, '.5f')]
        if self.error_n:
            parts.append(f'{item}.body_pos_error=' + format(self.error_total / self.error_n, '.5f'))
        if self.director is not None:
            parts.append(f'{item}.clip_switches=' + format(self.switch_total / self.finished, '.5f'))
        self.finished = self.completed = self.error_total = self.error_n = self.switch_total = 0.0
        print('[UnitPort][CMDMETRICS] ' + ' '.join(parts), flush=True)


# ------------------------------------------------------------------ the timeline the policy was trained against
#: Run directories this process already wrote a timeline into (one write per run).
_TIMELINE_WRITTEN = set()


def _rank():
    """This process's rank in a multi-GPU launch (torchrun's RANK, else LOCAL_RANK); 0 for a single process."""
    import os
    for key in ('RANK', 'LOCAL_RANK'):
        value = os.environ.get(key)
        if value not in (None, ''):
            return int(value)
    return 0


def timeline_arrays(env, timeline, spec, asset_name='robot'):
    """The timeline as the arrays of ``reference_timeline.npz``: joints in the policy's action order, key bodies
    relative to the env origin, quaternions (x, y, z, w)."""
    import numpy as np
    asset = env.scene[asset_name]
    order = _clips.policy_joint_order(env, asset_name, PARTIAL_JOINTS)
    names = list(asset.joint_names)
    bodies = list(asset.body_names)

    def floats(x):
        return x.detach().to('cpu').numpy().astype(np.float32)

    def joints(x):
        return floats(x if order is None else x[..., order])

    return dict(
        root_pos=floats(timeline.root_pos), root_quat=floats(timeline.root_quat),
        lin_vel=floats(timeline.lin_vel), ang_vel=floats(timeline.ang_vel),
        joint_pos=joints(timeline.joint_pos), joint_vel=joints(timeline.joint_vel),
        key_pos=floats(timeline.body_pos[:, :, timeline.key_ids]),
        clip_len=timeline.clip_len.detach().to('cpu').numpy().astype(np.int64),
        length=timeline.length.detach().to('cpu').numpy().astype(np.int64),
        period=timeline.period.detach().to('cpu').numpy().astype(np.int64),
        cycle_delta=floats(timeline.cycle_delta), dt=np.asarray(timeline.dt, dtype=np.float64),
        key_body_names=np.asarray([bodies[i] for i in timeline.key_ids], dtype=np.str_),
        joint_names=np.asarray(names if order is None else [names[i] for i in order.tolist()], dtype=np.str_),
        playback=np.asarray(spec['playback'], dtype=np.str_), on_end=np.asarray(spec.get('on_end') or '', dtype=np.str_),
        composition=np.asarray(spec['composition'], dtype=np.str_))


def write_timeline(env, timeline, spec, asset_name='robot'):
    """Write ``<run dir>/reference_timeline.npz`` once per run, from rank 0 only; the path, or None when this process
    writes none (no run directory: tests and evaluation; another rank)."""
    import os
    folder = _clips.run_dir()
    if folder is None or _rank() != 0:
        return None
    path = os.path.join(folder, TIMELINE_FILE)
    if path in _TIMELINE_WRITTEN:
        return path
    import numpy as np
    arrays = timeline_arrays(env, timeline, spec, asset_name)
    os.makedirs(folder, exist_ok=True)
    partial = path + '.partial'
    with open(partial, 'wb') as handle:
        np.savez(handle, **arrays)
    os.replace(partial, path)
    _TIMELINE_WRITTEN.add(path)
    shape = arrays['root_pos'].shape
    print(f'[UnitPort][train] Mimic reference timeline written: {path} ({shape[0]} clip(s) x {shape[1]} frames, '
          f"{arrays['joint_pos'].shape[-1]} joints, {arrays['key_pos'].shape[2]} key bodies)", flush=True)
    return path


def state(env, spec=None, asset_name='robot', key_body_names=None, clip_joint_names=None, manifests=None):
    """The env's one MimicState; the start event creates it with the compiled settings (and each package clip's
    frozen manifest)."""
    tracker = getattr(env, '_unitport_mimic', None)
    if tracker is None:
        if spec is None:
            raise ValueError('Mimic state requested before its start event ran')
        tracker = MimicState(env, _clips.with_manifests(spec, manifests), asset_name, key_body_names, clip_joint_names)
        env._unitport_mimic = tracker
    return tracker


# ------------------------------------------------------------------ start event
def idle_starts(director, clip, start):
    """With a Homing Motion, a share of the new episodes start in the idle pose (the way out of it is trained too):
    their clip becomes the idle track at its first frame. One rule for DeepMimic and BeyondMimic."""
    import torch
    if director is None or director.idle_share() <= 0.0:
        return clip, start
    pick = torch.rand(clip.shape[0], device=clip.device) < director.idle_share()
    return (torch.where(pick, torch.full_like(clip, director.idle_clip), clip),
            torch.where(pick, torch.zeros_like(start), start))


def reset_reference(env, env_ids, spec, key_body_names=None, clip_joint_names=None, item='mimic', asset_name='robot',
                    manifests=None):
    """Draw each episode's clip and start time and write that reference state to the simulator (RSI)."""
    import torch
    first = getattr(env, '_unitport_mimic', None) is None
    ids = _ilc.env_ids_tensor(env_ids, env.num_envs, env.device)
    if first and int(ids.numel()) != int(env.num_envs):
        raise ValueError('Mimic builds its reference at the first reset of every environment')
    tracker = state(env, spec, asset_name, key_body_names, clip_joint_names, manifests)
    n = int(ids.numel())
    if n == 0:
        return
    tracker.tally(env, ids, item)
    tl = tracker.timeline
    count = len(spec['clips'])
    if getattr(env, '_unitport_eval', False):
        clip = ids % count
        start = torch.zeros(n, dtype=torch.long, device=env.device)
    else:
        clip = torch.multinomial(tracker.weights, n, replacement=True) if count > 1 else torch.zeros(n, dtype=torch.long, device=env.device)
        if spec['random_start']:
            span = torch.where(tl.loop_clip[clip], tl.period[clip], torch.clamp(tl.length[clip] - 1, min=1))
            start = torch.floor(torch.rand(n, device=env.device) * span.float()).long()
        else:
            start = torch.zeros(n, dtype=torch.long, device=env.device)
        clip, start = idle_starts(tracker.director, clip, start)
    tracker.clip[ids] = clip
    tracker.start[ids] = start
    if tracker.director is not None:
        tracker.director.seed(ids, clip)
        tracker.anchor.reset(ids)
    tracker.err_sum[ids] = 0.0
    tracker.err_count[ids] = 0.0
    tracker.deviated[ids] = False
    loop = tracker.director.loop_mask()[ids] if tracker.director is not None else None
    frame, cycles = tl.index(clip, start, loop)
    ref = tl.target(clip, frame, cycles, _t(env.scene.env_origins)[ids])
    asset = env.scene[asset_name]
    _ilc.write_root_pose(asset, torch.cat((ref['root_pos'], ref['root_quat']), dim=-1), env_ids=ids)
    _ilc.write_root_velocity(asset, torch.cat((ref['lin_vel'], ref['ang_vel']), dim=-1), env_ids=ids)
    asset.write_joint_state_to_sim(ref['joint_pos'], ref['joint_vel'], env_ids=ids)


# ------------------------------------------------------------------ rewards
def term_reward(env, spec, term, asset_name='robot'):
    """One of the five tracking terms, exp(-scale x error), in [0, 1]."""
    if term not in TERMS:
        raise ValueError('Unknown Mimic tracking term: ' + str(term))
    return state(env, spec, asset_name).rewards(env)[term]


# ------------------------------------------------------------------ observations
def _measuring(env, width, asset_name='robot'):
    """Zeros of a Mimic row's width while Isaac Lab's ObservationManager measures its terms (before the start event
    built the reference), or None."""
    return _clips.measuring(env, STATE_ATTR, width, asset_name)


def _in_policy_order(env, x, asset_name='robot'):
    return _clips.in_policy_order(env, x, asset_name, PARTIAL_JOINTS)


def phase_observation(env, spec, octaves, asset_name='robot'):
    """sin / cos of the clip phase at 2^i times the base frequency, i < octaves."""
    import torch
    blank = _measuring(env, 2 * int(octaves), asset_name)
    if blank is not None:
        return blank
    tracker = state(env, spec, asset_name)
    tracker.tick(env)
    phi = tracker.timeline.phase(tracker.clip, tracker.k(env), tracker.loop_mask())
    parts = []
    for i in range(int(octaves)):
        angle = 2.0 * math.pi * (2 ** i) * phi
        parts += [torch.sin(angle), torch.cos(angle)]
    return torch.stack(parts, dim=-1)


def target_observation(env, spec, steps, asset_name='robot'):
    """Per future control step: root position change, root rotation (6D), joint angles (the policy's action order,
    relative to the default pose, as the robot's own are observed), key bodies (root-relative)."""
    import torch
    blank = _measuring(env, lambda j: len(steps) * (3 + 6 + j + 3 * key_body_count(env, spec, asset_name)), asset_name)
    if blank is not None:
        return blank
    tracker = state(env, spec, asset_name)
    cur = tracker.current(env)
    glob = bool(spec['obs']['global'])
    inv_cur = quat_conj(heading_quat(cur['root_quat']))
    default = _t(env.scene[asset_name].data.default_joint_pos)
    parts = []
    for ahead in steps:
        ref = tracker.reference(env, ahead=int(ahead))
        delta = ref['root_pos'] - cur['root_pos']
        rot = ref['root_quat']
        rel = ref['key_pos'] - ref['root_pos'].unsqueeze(1)
        if not glob:
            delta = quat_rotate(inv_cur, delta)
            rot = quat_mul(inv_cur, rot)
            inv_ref = quat_conj(heading_quat(ref['root_quat']))
            rel = quat_rotate(inv_ref.unsqueeze(1).expand(-1, rel.shape[1], -1), rel)
        joints = _in_policy_order(env, ref['joint_pos'] - default, asset_name)
        parts += [delta, tan_norm(rot), joints, rel.reshape(rel.shape[0], -1)]
    return torch.cat(parts, dim=-1)


def skill_observation(env, spec, count, asset_name='robot'):
    """One-hot of the clip the episode imitates (skill selector)."""
    import torch
    blank = _measuring(env, int(count), asset_name)
    if blank is not None:
        return blank
    tracker = state(env, spec, asset_name)
    tracker.tick(env)
    hot = torch.nn.functional.one_hot(tracker.clip.clamp(max=int(count) - 1), int(count)).float()
    return hot * (tracker.clip < int(count)).unsqueeze(-1).float()  # the idle pose imitates no clip


def target_dim(spec, num_joints, num_key_bodies):
    return len(spec['obs']['steps']) * (3 + 6 + int(num_joints) + 3 * int(num_key_bodies))


# ------------------------------------------------------------------ terminations
def pose_deviation(env, spec, asset_name='robot'):
    """True where the root or a key body is further than the limit from the reference (never on the first step)."""
    import torch
    tracker = state(env, spec, asset_name)
    cur = tracker.current(env)
    ref = tracker.reference(env)
    limit = float(spec['pose_deviation'])
    if tracker.track_root:
        root = torch.linalg.norm(cur['root_pos'] - ref['root_pos'], dim=-1)
        bodies = torch.linalg.norm(cur['key_pos'] - ref['key_pos'], dim=-1).max(dim=-1).values
    else:
        root = torch.abs(cur['root_pos'][:, 2] - ref['root_pos'][:, 2])
        err = tracker.errors(cur, ref)
        bodies = torch.sqrt(err['key_body_position'])
    out = (torch.maximum(root, bodies) > limit) & (_t(env.episode_length_buf) > 1)
    tracker.deviated |= out
    return out


def clip_end(env, spec, asset_name='robot'):
    """True where a clip played once reached its last frame, or the end of its return (success); never while a Motion Signals switch
    waits for that end (the switch, not the end, follows)."""
    import torch
    tracker = state(env, spec, asset_name)
    tracker.tick(env)
    if tracker.director is not None:
        # Each Motion's own end: only a Motion played once that stops there ends the episode.
        return tracker.stopped(env) & ~tracker.director.holding()
    if spec['playback'] != 'once':
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    # End: the clip's last frame. Return to default: the end of the return too, so the time limit is only a cap.
    done = tracker.ended(env) if spec['on_end'] == 'end' else tracker.k(env) >= tracker.timeline.length[tracker.clip] - 1
    return done if tracker.director is None else done & ~tracker.director.holding()


# ------------------------------------------------------------------ evaluation reads
def completion_rate(env):
    """1 where the episode reached the end of its clip without leaving the reference; after a Motion Signals switch,
    the end of the clip it plays now (``k`` restarts at a switch)."""
    tracker = state(env)
    k = tracker.k(env)
    return ((k >= tracker.timeline.clip_len[tracker.clip] - 1) & ~tracker.deviated).float()


def body_pos_error(env):
    """Mean distance (m) of the key bodies from the reference, root-relative, over the episode so far."""
    import torch
    tracker = state(env)
    return tracker.err_sum / torch.clamp(tracker.err_count, min=1.0)


def _now(env, asset_name='robot'):
    tracker = state(env, asset_name=asset_name)
    return tracker, tracker.current(env), tracker.reference(env)


def joint_pos_error(env, asset_name='robot'):
    """Root-mean-square joint angle distance (rad) from the reference, now."""
    import torch
    _, cur, ref = _now(env, asset_name)
    return torch.sqrt(torch.mean(torch.square(cur['joint_pos'] - ref['joint_pos']), dim=-1))


def joint_vel_error(env, asset_name='robot'):
    """Root-mean-square joint speed distance (rad/s) from the reference, now."""
    import torch
    _, cur, ref = _now(env, asset_name)
    return torch.sqrt(torch.mean(torch.square(cur['joint_vel'] - ref['joint_vel']), dim=-1))


def root_pos_error(env, asset_name='robot'):
    """Root distance (m) from the reference: in the world when the root is tracked there, else the height only."""
    import torch
    tracker, cur, ref = _now(env, asset_name)
    if tracker.track_root:
        return torch.linalg.norm(cur['root_pos'] - ref['root_pos'], dim=-1)
    return torch.abs(cur['root_pos'][:, 2] - ref['root_pos'][:, 2])


def root_vel_error(env, asset_name='robot'):
    """Root linear speed distance (m/s) from the reference, now."""
    import torch
    _, cur, ref = _now(env, asset_name)
    return torch.linalg.norm(cur['lin_vel'] - ref['lin_vel'], dim=-1)


def key_body_error(env, asset_name='robot'):
    """Mean distance (m) of the key bodies from the reference, each measured relative to its own root, now."""
    tracker, cur, ref = _now(env, asset_name)
    return tracker.errors(cur, ref)['_body_pos_error']
