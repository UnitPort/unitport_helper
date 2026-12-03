# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0
"""BeyondMimic tracking: the reference motion, its sampling and start event, rewards, observations, terminations.

One implementation read by the reset event, the eight tracking rewards, the reference observations and the
terminations of ``tracking@1`` (choreography_design.md §4.3). The method is BeyondMimic's motion tracking:

* the robot follows a reference of body poses taken from the engine's own forward kinematics of each frame;
* bodies are compared **anchor-relative**: the reference bodies are carried to the robot's anchor (its x / y and
  heading, the reference's height) before the position and orientation errors are taken; the anchor itself is also
  tracked in the world, and body velocities and joint positions / velocities are tracked directly;
* every term is ``exp(-(error / std)^2)``, the error a squared distance averaged over the bodies (or joints);
* episodes start on the reference at a time drawn by **failure-rate adaptive sampling**: the clip is cut into time
  bins, failures are counted per bin and smoothed in time (exponential moving average), a non-causal exponential
  kernel spreads a bin's weight onto the bins before it, and a uniform share keeps every bin reachable;
* the start state is the reference perturbed in root pose, root velocity and joint angles (RSI).
* the policy's copy of the reference rows may be jittered (uniform noise on the anchor orientation and the joint
  angles); the rewards and terminations compare with the clip itself.

Within a multi-category Task (Steering + Mimic, choreography_design.md §4.6) an env the other category owns this
episode sees the **stance reference** in the same observation slots: the stance joint angles now and at every future
step, zero joint velocity, the tilt error against the stance base orientation. Both env groups therefore share one
observation width; the tracking rewards and terminations are zero / quiet there. The stance is either given (joint
angles and a base orientation) or ``{"source": "clip_start"}``: the first frame of the first clip, its joint angles
and its anchor orientation (a choreographed clip opens at the dance stance).

The reference channel the policy observes leads the robot by one control step: it is the frame the next reward
judges. Quaternions are (x, y, z, w) throughout; ``il_compat`` converts at every simulator read and write.

Motion Signals (project_upgrade_design.md §20.4, D22) may switch an env's clip in the middle of its episode
(``clip_signals``): the reference is then re-anchored onto where it stood and cross-faded from it; ``k`` restarts at
the new clip's first frame, so the sampler, the clip end and every frame lookup stay clip-local. Without
``spec['signals']`` nothing of it runs.

The critic may also read privileged body state (choreography_design.md §8.11 A1, BeyondMimic's critic): every tracked
body's position and orientation in the robot's anchor frame, and the reference anchor's position and orientation in
that frame. The reference anchor orientation, heading included, can also be a policy input (A6); a deployed robot then
needs its heading. An orientation is observed as the first two columns of its rotation matrix (6 numbers). In an env
another Task category owns the reference anchor is the robot's own (zero offset, identity orientation).
"""

from __future__ import annotations

import math

from .reference_clips import (GROUND_FLOAT, LIFT_SPREAD_S, angular_velocity, collision_points, forward_rates,
                              heading_quat, lowest_point, number, quat_angle, quat_conj, quat_from_euler_xyz, quat_mul,
                              quat_rotate, quat_rotate_inverse, replay_bodies, resample, spread_lift, t as _t)
from . import reference_clips as _clips
from . import clip_signals as _signals
from application.training.isaac_lab import il_compat as _ilc

TERMS = ('anchor_pos', 'anchor_ori', 'body_pos', 'body_ori', 'body_lin_vel', 'body_ang_vel', 'joint_pos', 'joint_vel')
TERMINATIONS = ('anchor_height', 'anchor_tilt', 'support_height')
#: The penalties BeyondMimic adds to the tracking terms, each a ``reg_<key>`` below (weights <= 0). The one list:
#: the contract adapter (tracking_runtime) reads it from here.
REGULARIZERS = ('action_rate', 'action_acc', 'power', 'torque_headroom', 'joint_limit', 'self_collision',
                'undesired_contact')
#: The contact thresholds the penalties read (N), the torque share the headroom penalty allows.
REGULARIZATION_KEYS = ('torque_share', 'self_contact_force', 'ground_contact_force')
SAMPLING_MODES = ('adaptive', 'uniform', 'start')
#: How failures become draw weights: failures plus a uniform share (BeyondMimic), or a mix of the failure distribution
#: and an even one by the failure share (SONIC ``p = a * p_fail + (1 - a) / N``).
SAMPLING_WEIGHTINGS = ('additive', 'normalized')
#: Reference target jitter the policy observes (half-widths of uniform noise): anchor tilt and heading (rad), joints
#: (rad). The tracking rewards and terminations keep comparing with the clip itself.
JITTER_KEYS = ('ori_tilt', 'ori_yaw', 'joint')
#: Which jitter each reference observation row reads (the tilt error is blind to heading). The one list: the contract
#: adapter (tracking_runtime) gives the policy a jittered copy of exactly these rows.
JITTERED_ROWS = {'ref_joint_pos': ('joint',), 'ref_future': ('joint',), 'ref_tilt_error': ('ori_tilt',),
                 'ref_anchor_ori': ('ori_tilt', 'ori_yaw')}
#: Where body positions and orientations are compared: carried to the robot's anchor (BeyondMimic), or in the world.
BODY_FRAMES = ('anchor', 'world')
#: Which end effectors End-effector height watches when the Method names none: the support bodies (the feet), or
#: those and the hands the robot model tags (a robot without hand bodies keeps its feet).
END_EFFECTOR_SCOPES = ('feet', 'feet_and_hands')
#: The robot facts the compiler resolves and the start event hands over (names in the simulator's format).
BODY_KEYS = ('anchor_body', 'body_names', 'support_bodies', 'end_effector_bodies')
#: Where the compiler writes the tracked bodies it resolved into every term's settings (``spec['bodies']``): the
#: body observations size their rows from it before the start event has built the reference.
TRACKED_RESOLVED = 'tracked_resolved'
POSE_AXES = ('x', 'y', 'z', 'roll', 'pitch', 'yaw')
#: Control steps the observed reference runs ahead of the robot (the frame the next reward judges).
OBS_LEAD = 1
#: Where a derived stance reference is read from: the first frame of the first clip.
STANCE_SOURCES = ('clip_start',)
#: Steps between two training telemetry lines of the sampling and tracking errors.
REPORT_EVERY = 240
#: How the env-local reference fields re-anchor and fade after a clip switch (clip_signals.Reanchor).
REFERENCE_LAYOUT = {'anchor_pos': 'pos', 'anchor_quat': 'quat', 'body_pos': 'pos', 'body_quat': 'quat',
                    'body_lin_vel': 'vec', 'body_ang_vel': 'vec', 'joint_pos': 'plain', 'joint_vel': 'plain'}
#: Default widths derived from the clip statistics: joint std = share x the clip's RMS joint angle / speed.
JOINT_POS_STD_SHARE, JOINT_VEL_STD_SHARE = 0.44, 0.66
#: The anchor height limit is the clip's whole root height range plus this margin (m).
ANCHOR_HEIGHT_MARGIN = 0.008
_DOWN = (0.0, 0.0, -1.0)


# ------------------------------------------------------------------ settings
def _range(value):
    return isinstance(value, (list, tuple)) and len(value) == 2 and all(number(v) for v in value) and value[0] <= value[1]


def _names(value):
    return isinstance(value, list) and value and all(isinstance(v, str) and v for v in value) and len(set(value)) == len(value)


def validate_spec(spec):
    """The compiled BeyondMimic settings, checked where they are produced and again where they are consumed."""
    validate_settings(spec)
    validate_bodies(spec)
    return spec


def validate_bodies(spec):
    """The tracked bodies: the anchor, the distinct tracked set, the support bodies and the end effectors inside it."""
    if not isinstance(spec.get('anchor_body'), str) or not spec['anchor_body']:
        raise ValueError('tracking_anchor_missing')
    if not _names(spec.get('body_names')):
        raise ValueError('Tracking needs the distinct bodies it tracks')
    if not _names(spec.get('support_bodies')) or not set(spec['support_bodies']) <= set(spec['body_names']):
        raise ValueError('tracking_support_bodies_untracked')
    if not _names(spec.get('end_effector_bodies')) or not set(spec['end_effector_bodies']) <= set(spec['body_names']):
        raise ValueError('tracking_end_effectors_untracked')
    resolved = (spec.get('bodies') or {}).get(TRACKED_RESOLVED)
    if resolved is not None and list(resolved) != list(spec['body_names']):
        raise ValueError('tracking_bodies_unresolved: the body rows were sized for other bodies than the start event tracks')
    return spec


def validate_settings(spec):
    """Every setting but the robot's bodies: what the Task and the Method decide before a robot model is read."""
    if not isinstance(spec, dict):
        raise ValueError('Tracking settings must be an object')
    clips = spec.get('clips')
    if not isinstance(clips, list) or not clips:
        raise ValueError('Tracking needs at least one reference clip')
    for clip in clips:
        if not isinstance(clip, dict) or not isinstance(clip.get('format_id'), str) or not clip['format_id']:
            raise ValueError('Tracking clip needs its format')
        if not isinstance(clip.get('sha256'), str) or len(clip['sha256']) != 64:
            raise ValueError('Tracking clip needs its content digest')
        rng = clip.get('range')
        if rng is not None and not (isinstance(rng, list) and len(rng) == 2 and all(isinstance(v, int) for v in rng) and 0 <= rng[0] < rng[1]):
            raise ValueError('Tracking clip range must be an ordered pair of frame indices')
    if spec.get('body_frame', 'anchor') not in BODY_FRAMES:
        raise ValueError('Unknown tracking body frame: ' + str(spec.get('body_frame')))
    std = spec.get('std')
    if not isinstance(std, dict) or set(std) != set(TERMS) or not all(number(v) and v > 0 for v in std.values()):
        raise ValueError('Tracking std must give every tracking term a positive width')
    limits = spec.get('termination')
    if not isinstance(limits, dict) or set(limits) != set(TERMINATIONS) or not all(number(v) and v > 0 for v in limits.values()):
        raise ValueError('Tracking termination limits must all be positive')
    steps = spec.get('future_steps')
    if not isinstance(steps, list) or not steps or not all(isinstance(s, int) and not isinstance(s, bool) and s >= 1 for s in steps) \
            or len(set(steps)) != len(steps):
        raise ValueError('Tracking future window must list distinct positive control steps')
    sampling = spec.get('sampling')
    if not isinstance(sampling, dict) or sampling.get('mode') not in SAMPLING_MODES:
        raise ValueError('Unknown tracking sampling mode: ' + str((sampling or {}).get('mode')))
    if not (isinstance(sampling.get('kernel_size'), int) and not isinstance(sampling['kernel_size'], bool) and sampling['kernel_size'] >= 1):
        raise ValueError('Tracking sampling kernel size must be a positive whole number of bins')
    if not (number(sampling.get('kernel_lambda')) and 0 < sampling['kernel_lambda'] <= 1):
        raise ValueError('Tracking sampling kernel decay must lie in (0, 1]')
    if not (number(sampling.get('uniform_ratio')) and sampling['uniform_ratio'] >= 0):
        raise ValueError('Tracking sampling uniform share must be non-negative')
    if not (number(sampling.get('alpha')) and 0 < sampling['alpha'] <= 1):
        raise ValueError('Tracking sampling failure average rate must lie in (0, 1]')
    if not (number(sampling.get('bin_s')) and sampling['bin_s'] > 0):
        raise ValueError('Tracking sampling bin length must be positive seconds')
    weighting = sampling.get('weighting', 'additive')
    if weighting not in SAMPLING_WEIGHTINGS:
        raise ValueError('Unknown tracking sampling weighting: ' + str(weighting))
    if weighting == 'normalized':
        if not (number(sampling.get('adaptive_share')) and 0 <= sampling['adaptive_share'] <= 1):
            raise ValueError('Tracking sampling failure share must lie in [0, 1]')
        if sampling['mode'] == 'adaptive' and sampling['adaptive_share'] == 1:
            raise ValueError('tracking_sampling_uniform_zero')
    elif 'adaptive_share' in sampling:
        raise ValueError('Tracking sampling failure share applies to normalized weighting only')
    elif sampling['mode'] == 'adaptive' and sampling['uniform_ratio'] == 0:
        raise ValueError('tracking_sampling_uniform_zero')
    if 'failure_cap' in sampling and not (number(sampling['failure_cap']) and sampling['failure_cap'] >= 1):
        raise ValueError('Tracking sampling failure cap must be at least the mean failure rate (1)')
    rsi = spec.get('rsi')
    if not isinstance(rsi, dict) or not _range(rsi.get('joint')):
        raise ValueError('Tracking start perturbation needs a joint angle range')
    for key in ('pose', 'velocity'):
        table = rsi.get(key)
        if not isinstance(table, dict) or not set(table) <= set(POSE_AXES) or not all(_range(v) for v in table.values()):
            raise ValueError('Tracking start ' + key + ' perturbation must give ranges on x, y, z, roll, pitch, yaw')
    reg = spec.get('regularization')
    if reg is not None and (not isinstance(reg, dict) or set(reg) != set(REGULARIZATION_KEYS)
                            or not (number(reg['torque_share']) and reg['torque_share'] > 0)
                            or not all(number(reg[k]) and reg[k] >= 0 for k in ('self_contact_force', 'ground_contact_force'))):
        raise ValueError('Tracking regularization needs a positive torque share and non-negative contact forces')
    bodies = spec.get('bodies')
    if bodies is not None and (not isinstance(bodies, dict)
                               or bodies.get('end_effector_scope', 'feet') not in END_EFFECTOR_SCOPES
                               or not (bodies.get('end_effectors') is None or _names(bodies['end_effectors']))):
        raise ValueError('Unknown tracking end effectors: ' + str((bodies or {}).get('end_effector_scope')))
    if isinstance(bodies, dict) and TRACKED_RESOLVED in bodies and not _names(bodies[TRACKED_RESOLVED]):
        raise ValueError('tracking_bodies_unresolved: the resolved tracked bodies must be distinct names')
    stance = spec.get('stance')
    if isinstance(stance, dict) and 'source' in stance:
        if set(stance) != {'source'} or stance['source'] not in STANCE_SOURCES:
            raise ValueError('Unknown tracking stance source: ' + str(stance.get('source')))
    elif stance is not None:
        if not isinstance(stance, dict) or not _names(stance.get('joint_names')) \
                or not isinstance(stance.get('joint_pos'), list) or len(stance['joint_pos']) != len(stance['joint_names']) \
                or not all(number(v) for v in stance['joint_pos']):
            raise ValueError('Tracking stance needs one finite angle per named joint')
        quat = stance.get('base_quat')
        if not (isinstance(quat, list) and len(quat) == 4 and all(number(v) for v in quat) and sum(v * v for v in quat) > 1e-12):
            raise ValueError('Tracking stance needs its base orientation')
    if _signals.SPEC_KEY in spec:
        _signals.validate_signals(spec[_signals.SPEC_KEY], len(clips))
        if _signals.needs_idle(spec[_signals.SPEC_KEY]) and not (number(spec.get('stand_height')) and spec['stand_height'] > 0):
            raise ValueError('recover_stand_height_missing: the idle pose stands at the Robot node standing height')
    if 'jitter' in spec:
        validate_jitter(spec['jitter'])
    return spec


def validate_jitter(jitter):
    """Reference target jitter: positive half-widths keyed by JITTER_KEYS, at least one."""
    if not isinstance(jitter, dict) or not jitter or not set(jitter) <= set(JITTER_KEYS)             or not all(number(v) and v > 0 for v in jitter.values()):
        raise ValueError('Tracking target jitter must give positive half-widths on ' + ', '.join(JITTER_KEYS))
    return jitter


def with_manifests(spec, manifests):
    """The compiled settings with each clip's frozen MotionPackage manifest (the start event carries them, in clip order)."""
    return _clips.with_manifests(spec, manifests, 'Tracking')


def with_bodies(spec, bodies):
    """The compiled settings with the robot's bodies the compiler resolved (``bodies``: the BODY_KEYS)."""
    if bodies is None:
        return spec
    if not isinstance(bodies, dict) or set(bodies) != set(BODY_KEYS):
        raise ValueError('Tracking bodies must name the anchor, the tracked bodies and the support bodies')
    return dict(spec, **bodies)


def derived_defaults(stats):
    """The widths and the height limit a MotionPackage ``stats`` block implies (choreography_design.md §4.3).

    joint pose std = 0.44 x ``joint_pos_rms``, joint speed std = 0.66 x ``joint_vel_rms`` (so standing still on a
    dancing reference scores near zero), anchor height limit = the root height range + 8 mm; rounded to 1e-3."""
    if not isinstance(stats, dict):
        raise ValueError('tracking_stats_missing')
    pos, vel, root_z = stats.get('joint_pos_rms'), stats.get('joint_vel_rms'), stats.get('root_z')
    if not (number(pos) and pos > 0 and number(vel) and vel > 0 and _range(root_z)):
        raise ValueError('tracking_stats_invalid: joint_pos_rms and joint_vel_rms must be positive, root_z an ordered pair')
    out = dict(std=dict(joint_pos=round(JOINT_POS_STD_SHARE * pos, 3), joint_vel=round(JOINT_VEL_STD_SHARE * vel, 3)),
               termination=dict(anchor_height=round(float(root_z[1]) - float(root_z[0]) + ANCHOR_HEIGHT_MARGIN, 3)))
    if not all(v > 0 for v in out['std'].values()):
        raise ValueError('tracking_stats_degenerate: the clip barely moves its joints')
    return out


def load_clips(spec, joint_names, files=None, sku=None):
    """Each compiled clip as a MotionClip, checked against the launch files; a clip without a root cannot be tracked."""
    def check(clip, name):
        if clip.root_pos is None or clip.root_quat is None or clip.n_frames < 2:
            raise ValueError('tracking_clip_incomplete: ' + name)
    return _clips.load_clips(spec['clips'], joint_names, files, sku, check=check, label='Tracking')


# ------------------------------------------------------------------ the reference motion
class ReferenceMotion:
    """Every clip on the control period, padded to one length: tensors (C, L, ...); bodies are the tracked set."""

    def __init__(self, env, spec, clips, asset, joint_names):
        import torch
        self.device = env.device
        self.dt = float(env.step_dt)
        default_q = _t(asset.data.default_joint_pos)[0].clone()
        self.num_joints = int(default_q.shape[0])
        if len(joint_names) != len(clips):
            raise ValueError('Tracking needs one joint name list per clip')
        names = list(spec['body_names'])
        ids, found = asset.find_bodies(names, preserve_order=True)
        if list(found) != names:
            raise ValueError('Tracking bodies are absent on the robot: ' + ', '.join(sorted(set(names) - set(found))))
        self.body_ids = list(ids)
        anchor, found = asset.find_bodies([spec['anchor_body']], preserve_order=True)
        if list(found) != [spec['anchor_body']]:
            raise ValueError('Tracking anchor body is absent on the robot: ' + spec['anchor_body'])
        self.anchor_id = int(anchor[0])
        self.support = [names.index(b) for b in spec['support_bodies']]
        self.end_effectors = [names.index(b) for b in spec['end_effector_bodies']]
        self.geometry = collision_points(env, asset)
        if self.geometry is None:
            print("[UnitPort] Tracking floor: the robot's collision geometry could not be read from its USD, so the "
                  "reference and the start states are not checked against the ground", flush=True)
        signals = spec.get(_signals.SPEC_KEY)
        loops = _signals.loop_clips(signals) if signals is not None else set()
        frames = [self._assemble(env, clip, cols, asset, default_q, row.get('name') or f'clip {i + 1}', i in loops)
                  for i, (clip, cols, row) in enumerate(zip(clips, joint_names, spec['clips']))]
        # Motion Signals that home or end at idle hold the idle pose as one more track (clip_signals.needs_idle).
        self.clip_count = len(frames)
        self.idle_clip = None
        if signals is not None and _signals.needs_idle(signals):
            self.idle_clip = len(frames)
            frames.append(self._idle(env, asset, default_q, float(spec['stand_height'])))
        self.length = torch.tensor([f['root_pos'].shape[0] for f in frames], device=self.device)
        self.loop_clip = torch.tensor([i in loops for i in range(len(frames))], dtype=torch.bool, device=self.device)
        self.period = torch.clamp(self.length - 1, min=1)
        top = int(self.length.max())

        def stack(key):
            return torch.stack([torch.cat((f[key], f[key][-1:].expand(top - f[key].shape[0], *f[key].shape[1:])), 0)
                                for f in frames])
        for key in ('root_pos', 'root_quat', 'root_lin_vel', 'root_ang_vel', 'joint_pos', 'joint_vel',
                    'anchor_pos', 'anchor_quat', 'body_pos', 'body_quat', 'body_lin_vel', 'body_ang_vel', 'floor'):
            setattr(self, key, stack(key))
        # One loop cycle moves the reference by the anchor's x / y travel between the last and the first frame.
        delta = torch.stack([f['anchor_pos'][-1] - f['anchor_pos'][0] for f in frames])
        delta[:, 2] = 0.0
        self.cycle_delta = delta

    def _assemble(self, env, clip, cols, asset, default_q, name, loop=False):
        joint_ids, found = asset.find_joints(list(cols), preserve_order=True)
        if list(found) != list(cols):
            raise ValueError('Tracking clip joints are absent on the robot: ' + ', '.join(sorted(set(cols) - set(found))))
        root_pos, root_quat, joint = resample(clip, joint_ids, default_q, self.dt, self.device, label='Tracking')
        if loop:
            root_pos, root_quat, joint = _clips.close_loop(root_pos, root_quat, joint, self.dt, name, label='Tracking')
        return self._frames(env, asset, root_pos, root_quat, joint, name, loop)

    def _idle(self, env, asset, default_q, stand_height):
        """The idle track: the default joint angles at the Robot node standing height, level, held IDLE_S."""
        import torch
        n = max(2, int(round(_signals.IDLE_S / self.dt)) + 1)
        root_pos = torch.zeros((n, 3), device=self.device)
        root_pos[:, 2] = stand_height
        root_quat = torch.zeros((n, 4), device=self.device)
        root_quat[:, 3] = 1.0
        out = self._frames(env, asset, root_pos, root_quat, default_q.unsqueeze(0).expand(n, -1).clone(), 'idle pose', False)
        for key in ('root_lin_vel', 'root_ang_vel', 'joint_vel', 'body_lin_vel', 'body_ang_vel'):
            out[key] = torch.zeros_like(out[key])
        return out

    def _frames(self, env, asset, root_pos, root_quat, joint, name, loop):
        import torch
        body_pos, body_quat = replay_bodies(env, asset, root_pos, root_quat, joint, label='Tracking')
        floor = self._lift_out_of_floor(name, root_pos, body_pos, body_quat)
        lin, ang, jvel = forward_rates(root_pos, root_quat, joint, self.dt)
        b_lin = torch.zeros_like(body_pos)
        b_ang = torch.zeros_like(body_pos)
        b_lin[:-1] = (body_pos[1:] - body_pos[:-1]) / self.dt
        b_ang[:-1] = angular_velocity(body_quat[:-1], body_quat[1:], self.dt)
        b_lin[-1], b_ang[-1] = b_lin[-2], b_ang[-2]
        if loop:
            # the last frame of a loop is its first again
            lin[-1], ang[-1], jvel[-1], b_lin[-1], b_ang[-1] = lin[0], ang[0], jvel[0], b_lin[0], b_ang[0]
        ids = self.body_ids
        return dict(root_pos=root_pos, root_quat=root_quat, root_lin_vel=lin, root_ang_vel=ang, joint_pos=joint,
                    joint_vel=jvel, anchor_pos=body_pos[:, self.anchor_id], anchor_quat=body_quat[:, self.anchor_id],
                    body_pos=body_pos[:, ids], body_quat=body_quat[:, ids], body_lin_vel=b_lin[:, ids],
                    body_ang_vel=b_ang[:, ids], floor=floor)

    def _lift_out_of_floor(self, name, root_pos, body_pos, body_quat):
        """Raise the frames whose lowest collision point is below the ground (the env origin's height) until it is on
        it, the lift spread over neighbouring frames; in place. Returns each frame's clearance afterwards (m, NaN when
        the geometry is unknown), which the start event reads."""
        import torch
        if self.geometry is None:
            return torch.full((int(root_pos.shape[0]),), float('nan'), device=self.device)
        low = lowest_point(self.geometry, body_pos, body_quat)
        deficit = torch.clamp(-low, min=0.0)
        deepest = float(deficit.max())
        if deepest <= 1e-4:
            print(f'[UnitPort] Tracking floor: {name}: the reference stays on or above the ground '
                  f'(lowest collision point {float(low.min()) * 100:+.2f} cm)', flush=True)
            return low
        lift = spread_lift(deficit, int(round(LIFT_SPREAD_S / self.dt)))
        root_pos[:, 2] += lift
        body_pos[..., 2] += lift.view(-1, 1)
        print(f'[UnitPort] Tracking floor: {name}: {int((deficit > 1e-4).sum())} of {int(deficit.numel())} reference '
              f"frames reached up to {deepest * 100:.2f} cm into the ground on this robot's collision geometry; "
              f'they are raised onto it (largest lift {float(lift.max()) * 100:.2f} cm)', flush=True)
        return low + lift

    def frame(self, clip, k, loop=None):
        """The frame of absolute control step ``k`` on ``clip``: held at the clip's last frame, or wrapped where ``loop``
        (each env's playing Motion loops; None: none does)."""
        import torch
        k = torch.clamp(k, min=0, max=None)
        held = k.minimum(self.length[clip] - 1)
        return held if loop is None else torch.where(loop, k % self.period[clip], held)

    def offset(self, clip, k, loop=None):
        """The x / y travel of the loop cycles completed by step ``k`` (zero where the Motion does not loop)."""
        import torch
        if loop is None:
            return torch.zeros_like(self.cycle_delta[clip])
        cycles = torch.where(loop, torch.div(torch.clamp(k, min=0), self.period[clip], rounding_mode='floor'),
                             torch.zeros_like(k))
        return self.cycle_delta[clip] * cycles.unsqueeze(-1).float()


# ------------------------------------------------------------------ failure-rate adaptive sampling
class AdaptiveSampler:
    """Start times drawn over time bins weighted by recent failures (BeyondMimic adaptive sampling), all clips at once.

    Bins are ``bin_s`` long. A failure is counted in the bin of the frame the episode failed at; the per-bin counts of
    each env step are folded into a moving average with rate ``alpha``. With ``failure_cap`` a bin's average is first
    held at most ``failure_cap`` times the mean over all bins. ``additive`` weighting (BeyondMimic): the draw weight of
    a bin is its averaged failures plus ``uniform_ratio`` shared over all bins, convolved with the normalised kernel
    lambda^0..lambda^(K-1) over that bin and the K-1 bins after it (non-causal: a hard moment also raises the run-up to
    it). ``normalized`` weighting (SONIC): the failures, convolved the same way, normalised to a distribution p_fail;
    the draw probability is ``adaptive_share * p_fail + (1 - adaptive_share) / N`` over the N bins."""

    def __init__(self, lengths, dt, sampling, device):
        import torch
        self.cfg = dict(sampling)
        self.device = device
        self.lengths = lengths.long()
        per = float(sampling['bin_s']) / float(dt)
        self.bins = torch.tensor([int(int(n) // per) + 1 for n in self.lengths.tolist()], device=device)
        self.top = int(self.bins.max())
        self.valid = torch.arange(self.top, device=device).unsqueeze(0) < self.bins.unsqueeze(1)
        self.failed = torch.zeros((len(self.bins), self.top), device=device)
        size = int(sampling['kernel_size'])
        kernel = torch.tensor([float(sampling['kernel_lambda']) ** i for i in range(size)], device=device)
        self.kernel = kernel / kernel.sum()
        self.folded_at = -1
        self.metrics = dict(entropy=1.0, top1_prob=0.0, top1_bin=0.0)

    def bin_of(self, clip, frame):
        import torch
        b = torch.div(frame.long() * self.bins[clip], torch.clamp(self.lengths[clip], min=1), rounding_mode='floor')
        return torch.minimum(torch.clamp(b, min=0), self.bins[clip] - 1)

    def smooth(self, weight):
        """(C, B) weights convolved with the kernel over each bin and the K-1 after it, a clip's last bin held."""
        import torch
        size = int(self.kernel.numel())
        if size > 1:
            last = weight.gather(1, (self.bins - 1).unsqueeze(1))
            padded = torch.cat((torch.where(self.valid, weight, last), last.expand(-1, size - 1)), dim=1)
            weight = torch.nn.functional.conv1d(padded.unsqueeze(1), self.kernel.view(1, 1, -1)).squeeze(1) * self.valid
        return weight

    def capped(self):
        """The failure average, each bin held at ``failure_cap`` times the mean over all bins when a cap is set."""
        import torch
        cap = self.cfg.get('failure_cap')
        if cap is None:
            return self.failed
        mean = (self.failed * self.valid).sum() / self.valid.sum()
        return torch.minimum(self.failed, float(cap) * mean)

    def probabilities(self):
        """(C, B) draw probabilities over every clip's bins, zero past a clip's last bin."""
        total = float(self.valid.sum())
        failed = self.capped()
        if self.cfg.get('weighting', 'additive') == 'normalized':
            even = self.valid / total
            spread = self.smooth(failed * self.valid)
            mass = float(spread.sum())
            share = float(self.cfg['adaptive_share'])
            p = share * (spread / mass if mass > 0 else even) + (1.0 - share) * even
            return p / p.sum()
        weight = self.smooth((failed + float(self.cfg['uniform_ratio']) / total) * self.valid)
        return weight / weight.sum()

    def fold(self, step, clip=None, frame=None):
        """Bring the failure average up to env step ``step`` and add the failures (clip, frame) counted at it."""
        import torch
        alpha = float(self.cfg['alpha'])
        if step > self.folded_at:
            self.failed *= (1.0 - alpha) ** max(0, step - 1 - self.folded_at)
            counts = torch.zeros_like(self.failed)
            if clip is not None and int(clip.numel()):
                counts.index_put_((clip, self.bin_of(clip, frame)), torch.ones_like(clip, dtype=counts.dtype), accumulate=True)
            self.failed = alpha * counts + (1.0 - alpha) * self.failed
            self.folded_at = step
        elif clip is not None and int(clip.numel()):
            self.failed.index_put_((clip, self.bin_of(clip, frame)), alpha * torch.ones_like(clip, dtype=self.failed.dtype),
                                   accumulate=True)

    def decay_to(self, step):
        """The failure average as of the step before ``step`` (the draw at a reset reads the past steps only)."""
        if step - 1 > self.folded_at:
            self.failed *= (1.0 - float(self.cfg['alpha'])) ** (step - 1 - self.folded_at)
            self.folded_at = step - 1

    def draw(self, n):
        """(clip, frame) for ``n`` episodes; the frame lies uniformly inside its drawn bin."""
        import torch
        p = self.probabilities()
        flat = torch.multinomial(p.reshape(-1), int(n), replacement=True)
        clip, b = torch.div(flat, self.top, rounding_mode='floor'), flat % self.top
        u = torch.rand(int(n), device=self.device)
        frame = ((b.float() + u) / self.bins[clip].float() * (self.lengths[clip] - 1).float()).long()
        valid = p[self.valid]
        entropy = -(valid * torch.log(valid + 1e-12)).sum()
        count = int(self.valid.sum())
        top = int(torch.argmax(p.reshape(-1)))
        self.metrics = dict(entropy=float(entropy / math.log(count)) if count > 1 else 1.0, top1_prob=float(p.reshape(-1)[top]),
                            top1_bin=float(top % self.top) / float(self.bins[top // self.top]))
        return clip, frame


# ------------------------------------------------------------------ per-env state
class TrackingState:
    """Per-env episode state shared by the start event, the rewards, the observations and the terminations."""

    def __init__(self, env, spec, asset_name='robot', clip_joint_names=None, clips=None):
        import torch
        self.spec = validate_spec(spec)
        self.asset_name = asset_name
        asset = env.scene[asset_name]
        if not isinstance(clip_joint_names, list) or len(clip_joint_names) != len(spec['clips']):
            raise ValueError('Tracking needs the compiler-frozen joint names of every clip')
        clips = clips if clips is not None else load_clips(spec, clip_joint_names)
        self.ref = ReferenceMotion(env, spec, clips, asset, clip_joint_names)
        self.sampler = AdaptiveSampler(self.ref.length[:self.ref.clip_count], self.ref.dt, spec['sampling'], env.device)
        n = env.num_envs
        self.clip = torch.zeros(n, dtype=torch.long, device=env.device)
        self.start = torch.zeros(n, dtype=torch.long, device=env.device)
        self.active = torch.ones(n, dtype=torch.bool, device=env.device)
        self.stance_q = None
        self.stance_quat = None
        if (spec.get('stance') or {}).get('source') == 'clip_start':
            quat = self.ref.anchor_quat[0, 0]
            self.stance_q, self.stance_quat = self.ref.joint_pos[0, 0].clone(), quat / torch.linalg.norm(quat)
        elif spec.get('stance') is not None:
            q = _t(asset.data.default_joint_pos)[0].clone()
            ids, found = asset.find_joints(list(spec['stance']['joint_names']), preserve_order=True)
            if list(found) != list(spec['stance']['joint_names']):
                raise ValueError('Tracking stance joints are absent on the robot')
            q[list(ids)] = torch.tensor(spec['stance']['joint_pos'], dtype=q.dtype, device=q.device)
            quat = torch.tensor(spec['stance']['base_quat'], dtype=q.dtype, device=q.device)
            self.stance_q, self.stance_quat = q, quat / torch.linalg.norm(quat)
        self.cached_step = -1
        self.cached = None
        self.jitter_draws = {}  # name -> (env step, uniform [-1, 1] draw): jitter_noise
        self.finished = self.failures = self.switches = 0.0
        self.reported_at = 0
        self.item = 'mimic'
        self.director = self.anchor = self.signal_reader = None
        self.ticked_step = -1
        signals = spec.get(_signals.SPEC_KEY)
        if signals is not None:
            self.director = _signals.ClipDirector(signals, n, env.device, self.ref.dt, len(spec['clips']),
                                                  generator=_signals.practice_generator(env, env.device))
            self.anchor = _signals.Reanchor(n, env.device, REFERENCE_LAYOUT, ('anchor_pos', 'anchor_quat'))
            self.signal_reader = _signals.SignalReader(self.director.scan, asset_name)

    def k(self, env, ahead=0):
        return self.start + _t(env.episode_length_buf).long() + int(ahead)

    def loop_mask(self):
        """Envs whose playing Motion loops (None without Motion Signals)."""
        return None if self.director is None else self.director.loop_mask()

    def local(self, env, ahead=0, loop=None):
        """The reference ``ahead`` control steps after the current one relative to each env's origin (a loop's cycle
        travel included), carried and faded by a clip switch (no tick)."""
        r = self.ref
        k = self.k(env, ahead)
        loop = self.loop_mask() if loop is None else loop
        frame = r.frame(self.clip, k, loop)
        c = self.clip
        travel = r.offset(c, k, loop)
        out = dict(anchor_pos=r.anchor_pos[c, frame] + travel, anchor_quat=r.anchor_quat[c, frame],
                   body_pos=r.body_pos[c, frame] + travel.unsqueeze(1), body_quat=r.body_quat[c, frame],
                   body_lin_vel=r.body_lin_vel[c, frame], body_ang_vel=r.body_ang_vel[c, frame],
                   joint_pos=r.joint_pos[c, frame], joint_vel=r.joint_vel[c, frame])
        return out if self.anchor is None else self.anchor.apply(out, k)

    def target(self, env, ahead=0):
        """The reference ``ahead`` control steps after the current one, in the simulator's world."""
        self.tick(env)
        out = self.local(env, ahead)
        origin = _t(env.scene.env_origins)
        out['anchor_pos'] = out['anchor_pos'] + origin
        out['body_pos'] = out['body_pos'] + origin.unsqueeze(1)
        return out

    def ended(self, env):
        """The clip each env plays reached its last frame; a looping Motion ends at the last frame of every cycle, the
        idle pose never."""
        import torch
        k = self.k(env)
        done = k >= self.ref.length[self.clip] - 1
        if self.director is None:
            return done
        period = self.ref.period[self.clip]
        cycle = (k > 0) & (k % period == 0)  # the last frame, which is the first again
        return torch.where(self.director.loop_mask(), cycle, done) & ~self.director.idle_mask()

    def tick(self, env):
        """Motion Signals, once per env step at the first state access after physics: every env this item trains whose
        episode has run steps the director; an env it switches starts the new clip at its first frame, re-anchored onto
        the reference it leaves and faded from it."""
        if self.director is None:
            return
        import torch
        step = int(getattr(env, 'common_step_counter', 0) or 0)
        if step == self.ticked_step:
            return
        self.ticked_step = step
        buf = _t(env.episode_length_buf).long()
        k = self.k(env)
        last = self.ref.length[self.clip] - 1
        ended = self.ended(env)
        loop = self.director.loop_mask()
        progress = torch.where(loop, (k % self.ref.period[self.clip]).float() / self.ref.period[self.clip].float(),
                               (k.float() / last.clamp_min(1).float()).clamp(0.0, 1.0))
        progress = torch.where(self.director.idle_mask(), torch.zeros_like(progress), progress)
        played = torch.stack((ended.float(), k.clamp_min(0).float() * self.ref.dt, progress), dim=1)
        do, clip, blend_s = self.director.tick(self.signal_reader.read(env), played, ended, self.active & (buf > 0))
        if not bool(do.any()):
            return
        ids = torch.nonzero(do).squeeze(-1)
        snapshot = {key: value[ids] for key, value in self.local(env, loop=loop).items()}
        new = clip[ids]
        self.clip[ids] = new
        self.start[ids] = -buf[ids]
        steps = torch.round(blend_s[ids] / self.ref.dt).long()
        self.anchor.switch(ids, snapshot, self.ref.anchor_pos[new, 0], self.ref.anchor_quat[new, 0], steps)
        self.cached_step = -1

    def current(self, env):
        asset = env.scene[self.asset_name]
        data = asset.data
        ids, a = self.ref.body_ids, self.ref.anchor_id
        pos, quat = _t(data.body_pos_w), _ilc.body_quat_w(asset)
        return dict(anchor_pos=pos[:, a], anchor_quat=quat[:, a], body_pos=pos[:, ids], body_quat=quat[:, ids],
                    body_lin_vel=_t(data.body_lin_vel_w)[:, ids], body_ang_vel=_t(data.body_ang_vel_w)[:, ids],
                    joint_pos=_t(data.joint_pos), joint_vel=_t(data.joint_vel))

    @staticmethod
    def relative(ref, cur):
        """The reference bodies carried to the robot's anchor: its x / y and heading, the reference anchor's height."""
        import torch
        nb = ref['body_pos'].shape[1]
        shift = cur['anchor_pos'].clone()
        shift[:, 2] = ref['anchor_pos'][:, 2]
        turn = heading_quat(quat_mul(cur['anchor_quat'], quat_conj(ref['anchor_quat'])))
        turn_b = turn.unsqueeze(1).expand(-1, nb, -1)
        pos = shift.unsqueeze(1) + quat_rotate(turn_b, ref['body_pos'] - ref['anchor_pos'].unsqueeze(1))
        return pos, quat_mul(turn_b, ref['body_quat'])

    def compared(self, ref, cur):
        """The reference bodies where they are compared with the robot's: at the robot's anchor, or in the world."""
        if self.spec.get('body_frame', 'anchor') == 'world':
            return ref['body_pos'], ref['body_quat']
        return self.relative(ref, cur)

    def errors(self, cur, ref):
        """The eight squared tracking errors, one value per env (bodies and joints averaged)."""
        import torch
        rel_pos, rel_quat = self.compared(ref, cur)
        return dict(
            anchor_pos=torch.sum(torch.square(ref['anchor_pos'] - cur['anchor_pos']), dim=-1),
            anchor_ori=torch.square(quat_angle(quat_mul(ref['anchor_quat'], quat_conj(cur['anchor_quat'])))),
            body_pos=torch.sum(torch.square(rel_pos - cur['body_pos']), dim=-1).mean(-1),
            body_ori=torch.square(quat_angle(quat_mul(rel_quat, quat_conj(cur['body_quat'])))).mean(-1),
            body_lin_vel=torch.sum(torch.square(ref['body_lin_vel'] - cur['body_lin_vel']), dim=-1).mean(-1),
            body_ang_vel=torch.sum(torch.square(ref['body_ang_vel'] - cur['body_ang_vel']), dim=-1).mean(-1),
            joint_pos=torch.square(ref['joint_pos'] - cur['joint_pos']).mean(-1),
            joint_vel=torch.square(ref['joint_vel'] - cur['joint_vel']).mean(-1))

    def rewards(self, env):
        """The eight term rewards for the current step, computed once per step; zero where Mimic is not trained."""
        import torch
        step = int(getattr(env, 'common_step_counter', 0))
        if step == self.cached_step and self.cached is not None:
            return self.cached
        err = self.errors(self.current(env), self.target(env))
        on = self.active.float()
        std = self.spec['std']
        self.cached = {key: torch.exp(-err[key] / float(std[key]) ** 2) * on for key in TERMS}
        self.cached_step = step
        return self.cached

    # -------------------------------------------------------------- the stance reference (Steering envs)
    def _stance(self, env):
        if self.stance_q is None:
            raise ValueError('tracking_stance_missing: an env another Task category owns needs the dance stance reference')
        return self.stance_q, self.stance_quat

    def observed(self, env, ahead):
        """(joint angles, joint speeds, anchor rotation) the policy is shown ``ahead`` steps after the lead frame."""
        import torch
        ref = self.target(env, OBS_LEAD + int(ahead))
        q, qd, quat = ref['joint_pos'], ref['joint_vel'], ref['anchor_quat']
        if bool((~self.active).any()):
            sq, squat = self._stance(env)
            off = (~self.active).unsqueeze(-1)
            q = torch.where(off, sq.expand_as(q), q)
            qd = torch.where(off, torch.zeros_like(qd), qd)
            quat = torch.where(off, squat.expand_as(quat), quat)
        return q, qd, quat

    def reference_anchor(self, env):
        """(position, orientation) of the reference anchor at the lead frame in the world, and the robot's current
        state; the robot's own anchor in an env another Task category owns (no offset, no rotation to follow)."""
        import torch
        ref, cur = self.target(env, OBS_LEAD), self.current(env)
        pos, quat = ref['anchor_pos'], ref['anchor_quat']
        if bool((~self.active).any()):
            off = (~self.active).unsqueeze(-1)
            pos = torch.where(off, cur['anchor_pos'], pos)
            quat = torch.where(off, cur['anchor_quat'], quat)
        return pos, quat, cur

    def tally(self, env, ids, failed):
        """Count the episodes ending now and print their failure share and the sampling spread now and then."""
        if getattr(env, '_unitport_eval', False) or int(ids.numel()) == 0:
            return
        self.finished += float(ids.numel())
        self.failures += float(failed.float().sum())
        if self.director is not None:
            self.switches += float(self.director.switches[ids].sum())
        step = int(getattr(env, 'common_step_counter', 0))
        if step - self.reported_at < REPORT_EVERY or self.finished == 0:
            return
        self.reported_at = step
        m = self.sampler.metrics
        parts = [f'{self.item}.failure_rate=' + format(self.failures / self.finished, '.5f'),
                 f'{self.item}.sampling_entropy=' + format(m['entropy'], '.5f'),
                 f'{self.item}.sampling_top1_prob=' + format(m['top1_prob'], '.5f')]
        if self.director is not None:
            parts.append(f'{self.item}.clip_switches=' + format(self.switches / self.finished, '.5f'))
        print('[UnitPort][CMDMETRICS] ' + ' '.join(parts), flush=True)
        self.finished = self.failures = self.switches = 0.0


def state(env, spec=None, asset_name='robot', clip_joint_names=None, bodies=None, manifests=None):
    """The env's one TrackingState; the start event creates it with the compiled settings and the robot's bodies."""
    tracker = getattr(env, '_unitport_tracking', None)
    if tracker is None:
        if spec is None or (bodies is None and not all(key in spec for key in BODY_KEYS)):
            raise ValueError('Tracking state requested before its start event ran')
        tracker = TrackingState(env, with_manifests(with_bodies(spec, bodies), manifests), asset_name, clip_joint_names)
        env._unitport_tracking = tracker
    return tracker


def _owner_claim(env, ids, item):
    """Which of ``ids`` this item owns this episode when one policy trains several Task categories (None: all)."""
    from .task_recovery import owner_mask
    return owner_mask(env, ids, item)


def _uniform(lo, hi, shape, device):
    import torch
    return lo + torch.rand(shape, device=device) * (hi - lo)


# ------------------------------------------------------------------ start event
def reset_reference(env, env_ids, spec, clip_joint_names=None, item='mimic', asset_name='robot', bodies=None,
                    manifests=None):
    """Count the failures of the episodes ending now, draw each new episode's clip and start time, and write that
    reference state, perturbed, to the simulator (RSI). Envs another Task category owns are left to their own start."""
    import torch
    first = getattr(env, '_unitport_tracking', None) is None
    ids = _ilc.env_ids_tensor(env_ids, env.num_envs, env.device)
    if first and int(ids.numel()) != int(env.num_envs):
        raise ValueError('Tracking builds its reference at the first reset of every environment')
    tracker = state(env, spec, asset_name, clip_joint_names, bodies, manifests)
    tracker.item = item
    if int(ids.numel()) == 0:
        return
    step = int(getattr(env, 'common_step_counter', 0) or 0)
    sampler = tracker.sampler
    ending = ids[tracker.active[ids]]
    failed = torch.zeros(int(ending.numel()), dtype=torch.bool, device=env.device)
    term = getattr(env, 'termination_manager', None)
    if step > 0 and term is not None and getattr(term, 'terminated', None) is not None:
        failed = _t(term.terminated)[ending].bool()
    tracker.tally(env, ending, failed)
    if getattr(env, '_unitport_eval', False):
        # an evaluation episode is not training signal: its failures never reach the sampler's average
        failed = torch.zeros_like(failed)
    if tracker.ref.idle_clip is not None:
        failed = failed & (tracker.clip[ending] != tracker.ref.idle_clip)  # the sampler bins clip frames only
    loop = tracker.loop_mask()
    fail_clip = tracker.clip[ending][failed]
    fail_frame = tracker.ref.frame(fail_clip, tracker.k(env)[ending][failed],
                                   None if loop is None else loop[ending][failed])
    sampler.decay_to(step)
    mine = _owner_claim(env, ids, item)
    if mine is not None:
        tracker.active[ids] = mine
        ids = ids[mine]
    else:
        tracker.active[ids] = True
    n = int(ids.numel())
    if n > 0:
        count = len(spec['clips'])
        if getattr(env, '_unitport_eval', False) or spec['sampling']['mode'] == 'start':
            clip = ids % count
            start = torch.zeros(n, dtype=torch.long, device=env.device)
        elif spec['sampling']['mode'] == 'uniform':
            clip = torch.randint(count, (n,), device=env.device)
            start = torch.floor(torch.rand(n, device=env.device) * tracker.ref.length[clip].float()).long()
        else:
            clip, start = sampler.draw(n)
        if not getattr(env, '_unitport_eval', False):
            from .task_mimic import idle_starts
            clip, start = idle_starts(tracker.director, clip, start)
        tracker.clip[ids] = clip
        tracker.start[ids] = start
        if tracker.director is not None:
            tracker.director.seed(ids, clip)
            tracker.anchor.reset(ids)
        write_start(env, tracker, ids, perturb=not getattr(env, '_unitport_eval', False), asset_name=asset_name)
    sampler.fold(step, fail_clip, fail_frame)


def write_start(env, tracker, ids, perturb=True, asset_name='robot'):
    """Write the reference root and joint state at each env's start frame, perturbed by the RSI ranges."""
    import torch
    r, rsi = tracker.ref, tracker.spec['rsi']
    n = int(ids.numel())
    clip = tracker.clip[ids]
    frame = r.frame(clip, tracker.start[ids])
    pos = r.root_pos[clip, frame] + _t(env.scene.env_origins)[ids]
    quat = r.root_quat[clip, frame]
    lin, ang = r.root_lin_vel[clip, frame].clone(), r.root_ang_vel[clip, frame].clone()
    joint, jvel = r.joint_pos[clip, frame].clone(), r.joint_vel[clip, frame]
    asset = env.scene[asset_name]
    if perturb:
        def draw(table):
            lo = torch.tensor([float(table.get(a, (0.0, 0.0))[0]) for a in POSE_AXES], device=env.device)
            hi = torch.tensor([float(table.get(a, (0.0, 0.0))[1]) for a in POSE_AXES], device=env.device)
            return _uniform(lo, hi, (n, 6), env.device)
        dp = draw(rsi['pose'])
        pos = pos + dp[:, :3]
        quat = quat_mul(quat_from_euler_xyz(dp[:, 3], dp[:, 4], dp[:, 5]), quat)
        dv = draw(rsi['velocity'])
        lin, ang = lin + dv[:, :3], ang + dv[:, 3:]
        joint = joint + _uniform(float(rsi['joint'][0]), float(rsi['joint'][1]), joint.shape, env.device)
        limits = _t(asset.data.soft_joint_pos_limits)[ids]
        joint = torch.minimum(torch.maximum(joint, limits[..., 0]), limits[..., 1])
    _ilc.write_root_pose(asset, torch.cat((pos, quat), dim=-1), env_ids=ids)
    _ilc.write_root_velocity(asset, torch.cat((lin, ang), dim=-1), env_ids=ids)
    asset.write_joint_state_to_sim(joint, jvel, env_ids=ids)
    drawn = pos[:, 2] - _origin_z(env, ids) - r.root_pos[clip, frame][:, 2]
    _start_on_floor(env, tracker, ids, pos, quat, r.floor[clip, frame] + drawn, asset)


def _origin_z(env, ids):
    return _t(env.scene.env_origins)[ids, 2]


def _start_on_floor(env, tracker, ids, pos, quat, estimate, asset):
    """Raise each start whose lowest collision point the engine puts below the ground (the RSI drew it down or
    tilted a foot in) to ``GROUND_FLOAT`` above it. The lowest point is measured on the engine's body poses for the
    state just written; where those read stale, ``estimate`` (the reference clearance moved by the drawn height)
    stands in."""
    import torch
    r = tracker.ref
    if r.geometry is None:
        return
    low = estimate
    try:
        bodies = _t(asset.data.body_pos_w)[ids]
        fresh = bool(torch.isfinite(bodies).all()) and torch.allclose(bodies[:, 0], pos, atol=1e-3)
    except (AttributeError, ValueError, IndexError, TypeError):
        fresh = False
    if fresh:
        low = lowest_point(r.geometry, bodies, _ilc.body_quat_w(asset)[ids]) - _origin_z(env, ids)
    sunk = torch.isfinite(low) & (low < 0.0)
    if bool(sunk.any()):
        placed = pos.clone()
        placed[:, 2] += torch.where(sunk, GROUND_FLOAT - low, torch.zeros_like(low))
        _ilc.write_root_pose(asset, torch.cat((placed, quat), dim=-1), env_ids=ids)
    if not getattr(tracker, 'floor_reported', False):
        tracker.floor_reported = True
        how = "measured on the engine's body poses" if fresh else 'estimated from the reference (stale body read)'
        if bool(sunk.any()):
            print(f'[UnitPort] Tracking floor: first reset, {int(sunk.sum())} of {int(ids.numel())} start states '
                  f'reached into the ground (deepest {float((-low[sunk]).max()) * 100:.2f} cm, {how}); each is raised '
                  f'to {GROUND_FLOAT * 1000:.0f} mm above it', flush=True)
        else:
            print(f'[UnitPort] Tracking floor: first reset, all {int(ids.numel())} start states on or above the '
                  f'ground ({how})', flush=True)


# ------------------------------------------------------------------ rewards
def term_reward(env, spec, term, asset_name='robot'):
    """One of the eight tracking terms, exp(-(error / std)^2), in [0, 1]."""
    if term not in TERMS:
        raise ValueError('Unknown tracking term: ' + str(term))
    return state(env, spec, asset_name).rewards(env)[term]


# ------------------------------------------------------------------ regularization (penalties, weights <= 0)
#: Sensor the self-collision penalty reads: every robot body against every robot body (env_cfg_compiler emits it).
SELF_CONTACT_SENSOR = 'tracking_self_contact'
#: Sensor the body contact penalty reads: the robot's bodies other than the end effectors against the ground.
GROUND_CONTACT_SENSOR = 'tracking_ground_contact'


def _partner_forces(sensor, matrix):
    """The force matrix (envs, bodies, partners, 3) limited to the filtered partners; a total-force reading (ground
    included) is the first column when the engine keeps one."""
    matrix = _t(matrix)
    partners = getattr(sensor, 'num_filter_objects', None)
    if partners and matrix.shape[2] > partners:
        matrix = matrix[:, :, -int(partners):]
    return matrix


def _active(env, spec, asset_name):
    return state(env, spec, asset_name).active.float()


def reg_action_rate(env, spec, asset_name='robot'):
    """Sum over action dimensions of the squared change since the previous step."""
    import torch
    m = env.action_manager
    return torch.sum(torch.square(_t(m.action) - _t(m.prev_action)), dim=1) * _active(env, spec, asset_name)


def reg_action_acc(env, spec, asset_name='robot'):
    """Sum of the squared second difference a_t - 2 a_(t-1) + a_(t-2); the step before an episode's first is zero."""
    import torch
    m = env.action_manager
    a, p = _t(m.action), _t(m.prev_action)
    p2 = getattr(env, '_unitport_tracking_prev2', None)
    if p2 is None or p2.shape != p.shape:
        p2 = torch.zeros_like(p)
    fresh = (_t(env.episode_length_buf) <= 1).unsqueeze(-1)
    p2 = torch.where(fresh, torch.zeros_like(p2), p2)
    out = torch.sum(torch.square(a - 2.0 * p + p2), dim=1)
    env._unitport_tracking_prev2 = p.clone()
    return out * _active(env, spec, asset_name)


def reg_power(env, spec, asset_name='robot'):
    """Mechanical power the actuators put out [W]: sum of max(torque * joint speed, 0)."""
    import torch
    asset = env.scene[asset_name]
    return torch.sum(torch.clamp(_ilc.applied_effort(asset) * _t(asset.data.joint_vel), min=0.0), dim=1) * _active(env, spec, asset_name)


def reg_torque_headroom(env, spec, asset_name='robot'):
    """Sum of relu(|torque| / effort limit - share)^2: zero while every joint stays under ``share`` of its limit."""
    import torch
    asset = env.scene[asset_name]
    tq, lim = torch.nan_to_num(_ilc.applied_effort(asset)), _t(asset.data.joint_effort_limits)
    usable = torch.isfinite(lim) & (lim > 0)
    ratio = torch.where(usable, torch.abs(tq) / torch.where(usable, lim, torch.ones_like(lim)), torch.zeros_like(lim))
    share = float(spec['regularization']['torque_share'])
    return torch.sum(torch.square(torch.relu(ratio - share)), dim=1) * _active(env, spec, asset_name)


def reg_joint_limit(env, spec, asset_name='robot'):
    """Sum over joints of how far each is past its soft position limits [rad]."""
    import torch
    data = env.scene[asset_name].data
    q, lim = _t(data.joint_pos), _t(data.soft_joint_pos_limits)
    out = torch.clamp(lim[..., 0] - q, min=0.0) + torch.clamp(q - lim[..., 1], min=0.0)
    return torch.sum(out, dim=1) * _active(env, spec, asset_name)


def reg_self_collision(env, spec, asset_name='robot'):
    """1 when any pair of the robot's own bodies pushes on each other harder than the threshold this step, else 0."""
    import torch
    sensor = env.scene.sensors[SELF_CONTACT_SENSOR]
    matrix = sensor.data.force_matrix_w
    if matrix is None:
        raise RuntimeError('The self-collision penalty reads robot-to-robot contact, but its sensor has no partners')
    force = torch.linalg.norm(_partner_forces(sensor, matrix), dim=-1).flatten(1)
    hit = torch.any(force > float(spec['regularization']['self_contact_force']), dim=1)
    return hit.float() * _active(env, spec, asset_name)


def _unfiltered(sensor):
    """True for a contact sensor configured with no contact partners: it reports each body's net force only."""
    cfg = getattr(sensor, 'cfg', None)
    return cfg is not None and not (getattr(cfg, 'filter_prim_paths_expr', None)
                                    or getattr(cfg, 'filter_shape_prim_expr', None))


def reg_undesired_contact(env, spec, asset_name='robot'):
    """How many of the robot's bodies other than the end effectors the ground pushes on harder than the threshold
    this step (BeyondMimic undesired_contacts); the sensor watches exactly those bodies. A sensor with no partners
    (the PhysX escape) gives each body's net contact force, which is what BeyondMimic itself reads."""
    import torch
    sensor = env.scene.sensors[GROUND_CONTACT_SENSOR]
    matrix = sensor.data.force_matrix_w
    if matrix is not None:
        force = torch.linalg.norm(_partner_forces(sensor, matrix).sum(dim=2), dim=-1)
    elif _unfiltered(sensor) and getattr(sensor.data, 'net_forces_w', None) is not None:
        force = torch.linalg.norm(sensor.data.net_forces_w, dim=-1)
    else:
        raise RuntimeError('The body contact penalty reads contact with the ground, but its sensor has no ground partner')
    hit = force > float(spec['regularization']['ground_contact_force'])
    return hit.sum(dim=1).float() * _active(env, spec, asset_name)


# ------------------------------------------------------------------ observations
def _default_q(env, asset_name):
    return _t(env.scene[asset_name].data.default_joint_pos)


#: The issue a policy that leaves a joint of the tracked robot undriven is refused with.
PARTIAL_JOINTS = 'tracking_policy_joints_partial'


def policy_joint_order(env, asset_name='robot'):
    """The asset's joint indices in the policy's action order, or None when that is the asset's own order (the one
    implementation is ``reference_clips.policy_joint_order``, shared with Mimic)."""
    return _clips.policy_joint_order(env, asset_name, PARTIAL_JOINTS)


def _in_policy_order(env, x, asset_name='robot'):
    return _clips.in_policy_order(env, x, asset_name, PARTIAL_JOINTS)


def _measuring(env, width, asset_name='robot'):
    """Zeros of a reference row's width while Isaac Lab's ObservationManager measures its terms, or None."""
    return _clips.measuring(env, '_unitport_tracking', width, asset_name)


def _jitter(env, spec, keys):
    """The half-widths of ``keys`` this term's settings jitter, or None: only the policy's copy of a reference row
    carries ``jitter`` (the critic's, the rewards' and the terminations' never do), and an evaluation episode
    observes the clip itself."""
    jitter = (spec or {}).get('jitter')
    if not jitter or getattr(env, '_unitport_eval', False) or not set(keys) & set(jitter):
        return None
    return jitter


def jitter_noise(env, tracker, name, shape, like):
    """Uniform [-1, 1] noise drawn once per env step per ``name``: every reference row and look-ahead frame of that
    step reads the same perturbed target (the tilt error and the heading row agree on one orientation)."""
    import torch
    step = int(getattr(env, 'common_step_counter', 0) or 0)
    cache = tracker.jitter_draws
    hit = cache.get(name)
    if hit is None or hit[0] != step or tuple(hit[1].shape) != tuple(shape):
        hit = cache[name] = (step, torch.rand(tuple(shape), dtype=like.dtype, device=like.device) * 2.0 - 1.0)
    return hit[1]


def jitter_joints(env, tracker, spec, q):
    """Reference joint angles plus uniform noise of half-width ``jitter.joint`` in the envs this item trains."""
    jitter = _jitter(env, spec, ('joint',))
    if jitter is None:
        return q
    on = tracker.active.unsqueeze(-1).to(q.dtype)
    return q + jitter_noise(env, tracker, 'joint', q.shape, q) * float(jitter['joint']) * on


def jitter_quat(env, tracker, spec, quat):
    """A reference anchor orientation turned by uniform roll / pitch (``ori_tilt``) and yaw (``ori_yaw``) noise about
    the world axes, in the envs this item trains."""
    import torch
    jitter = _jitter(env, spec, ('ori_tilt', 'ori_yaw'))
    if jitter is None:
        return quat
    tilt, yaw = float(jitter.get('ori_tilt', 0.0)), float(jitter.get('ori_yaw', 0.0))
    half = torch.tensor([tilt, tilt, yaw], dtype=quat.dtype, device=quat.device)
    on = tracker.active.unsqueeze(-1).to(quat.dtype)
    r = jitter_noise(env, tracker, 'ori', (quat.shape[0], 3), quat) * half * on
    return quat_mul(quat_from_euler_xyz(r[:, 0], r[:, 1], r[:, 2]), quat)


def ref_joint_pos(env, spec, asset_name='robot'):
    """The reference joint angles at the lead frame, relative to the default pose (as the robot's own are observed)."""
    blank = _measuring(env, lambda j: j, asset_name)
    if blank is not None:
        return blank
    tracker = state(env, spec, asset_name)
    q, _, _ = tracker.observed(env, 0)
    return _in_policy_order(env, jitter_joints(env, tracker, spec, q) - _default_q(env, asset_name), asset_name)


def ref_joint_vel(env, spec, asset_name='robot'):
    """The reference joint speeds at the lead frame."""
    blank = _measuring(env, lambda j: j, asset_name)
    if blank is not None:
        return blank
    return _in_policy_order(env, state(env, spec, asset_name).observed(env, 0)[1], asset_name)


def ref_future(env, spec, steps, asset_name='robot'):
    """The reference joint angles ``steps`` control steps after the lead frame, relative to the default pose; a clip
    holds its last frame rather than wrapping."""
    import torch
    blank = _measuring(env, lambda j: j * len(steps), asset_name)
    if blank is not None:
        return blank
    tracker = state(env, spec, asset_name)
    default = _default_q(env, asset_name)
    return torch.cat([_in_policy_order(env, jitter_joints(env, tracker, spec, tracker.observed(env, int(h))[0]) - default,
                                       asset_name) for h in steps], dim=-1)


def _down_in(quat):
    import torch
    down = torch.tensor(_DOWN, dtype=quat.dtype, device=quat.device).expand(quat.shape[0], 3)
    return quat_rotate_inverse(quat, down)


def ref_tilt_error(env, spec, asset_name='robot'):
    """Gravity seen from the reference anchor minus gravity seen from the robot's: the tilt error, blind to yaw."""
    blank = _measuring(env, 3, asset_name)
    if blank is not None:
        return blank
    tracker = state(env, spec, asset_name)
    _, _, quat = tracker.observed(env, 0)
    return _down_in(jitter_quat(env, tracker, spec, quat)) - _down_in(tracker.current(env)['anchor_quat'])


def actuator_force(env, asset_name='robot'):
    """The force (torque) each joint's actuator applies now."""
    return _in_policy_order(env, _ilc.applied_effort(env.scene[asset_name]), asset_name)


def tracked_count(spec):
    """How many bodies are tracked, read from the list the compiler resolved into the settings."""
    names = ((spec or {}).get('bodies') or {}).get(TRACKED_RESOLVED)
    if not _names(names):
        raise ValueError('tracking_bodies_unresolved: the compiler resolves the tracked bodies before their rows are sized')
    return len(names)


def rot6(quat):
    """The first two columns of each (x, y, z, w) quaternion's rotation matrix, row by row (BeyondMimic's
    ``matrix_from_quat(q)[..., :2]``): an orientation as 6 continuous numbers."""
    import torch
    x, y, z, w = quat.unbind(-1)
    return torch.stack((1 - 2 * (y * y + z * z), 2 * (x * y - z * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z),
                        2 * (x * z - y * w), 2 * (y * z + x * w)), dim=-1)


def anchor_relative(robot_pos, robot_quat, pos, quat):
    """(position, orientation) of a pose in the robot anchor's frame (Isaac Lab ``subtract_frame_transforms``)."""
    return quat_rotate_inverse(robot_quat, pos - robot_pos), quat_mul(quat_conj(robot_quat), quat)


def body_pos_b(env, spec, asset_name='robot'):
    """Each tracked body's position in the robot's anchor frame (critic only)."""
    blank = _measuring(env, lambda j: 3 * tracked_count(spec), asset_name)
    if blank is not None:
        return blank
    cur = state(env, spec, asset_name).current(env)
    nb = cur['body_pos'].shape[1]
    pos, _ = anchor_relative(cur['anchor_pos'].unsqueeze(1).expand(-1, nb, -1), cur['anchor_quat'].unsqueeze(1).expand(-1, nb, -1),
                             cur['body_pos'], cur['body_quat'])
    return pos.reshape(pos.shape[0], -1)


def body_ori_b(env, spec, asset_name='robot'):
    """Each tracked body's orientation in the robot's anchor frame, 6 numbers a body (critic only)."""
    blank = _measuring(env, lambda j: 6 * tracked_count(spec), asset_name)
    if blank is not None:
        return blank
    cur = state(env, spec, asset_name).current(env)
    nb = cur['body_pos'].shape[1]
    _, quat = anchor_relative(cur['anchor_pos'].unsqueeze(1).expand(-1, nb, -1), cur['anchor_quat'].unsqueeze(1).expand(-1, nb, -1),
                              cur['body_pos'], cur['body_quat'])
    return rot6(quat).reshape(quat.shape[0], -1)


def ref_anchor_pos_b(env, spec, asset_name='robot'):
    """The reference anchor's position (the one the anchor rewards judge) in the robot's anchor frame, at the lead frame."""
    blank = _measuring(env, 3, asset_name)
    if blank is not None:
        return blank
    pos, quat, cur = state(env, spec, asset_name).reference_anchor(env)
    return anchor_relative(cur['anchor_pos'], cur['anchor_quat'], pos, quat)[0]


def ref_anchor_ori(env, spec, asset_name='robot'):
    """The reference anchor's orientation in the robot's anchor frame, heading included, at the lead frame (6 numbers);
    a deployed policy reading it needs the robot's heading."""
    blank = _measuring(env, 6, asset_name)
    if blank is not None:
        return blank
    tracker = state(env, spec, asset_name)
    pos, quat, cur = tracker.reference_anchor(env)
    return rot6(anchor_relative(cur['anchor_pos'], cur['anchor_quat'], pos, jitter_quat(env, tracker, spec, quat))[1])


def reference_dim(num_joints, steps):
    """Width of the reference observations: joint angles, speeds, one angle vector per future step, tilt error."""
    return int(num_joints) * (2 + len(steps)) + 3


# ------------------------------------------------------------------ terminations
def anchor_height(env, spec, asset_name='robot'):
    """The anchor is further above or below the reference anchor than the limit."""
    import torch
    tracker = state(env, spec, asset_name)
    ref, cur = tracker.target(env), tracker.current(env)
    return (torch.abs(ref['anchor_pos'][:, 2] - cur['anchor_pos'][:, 2]) > float(spec['termination']['anchor_height'])) & tracker.active


def anchor_tilt(env, spec, asset_name='robot'):
    """The anchor's tilt differs from the reference's by more than the limit, measured as 1 - cos of the tilt."""
    import torch
    tracker = state(env, spec, asset_name)
    ref, cur = tracker.target(env), tracker.current(env)
    gap = torch.abs(_down_in(ref['anchor_quat'])[:, 2] - _down_in(cur['anchor_quat'])[:, 2])
    return (gap > float(spec['termination']['anchor_tilt'])) & tracker.active


def support_height(env, spec, asset_name='robot'):
    """An end effector (the feet, and the hands when the scope says so) is further above or below its
    anchor-relative reference than the limit; the term keeps its historical name."""
    import torch
    tracker = state(env, spec, asset_name)
    ref, cur = tracker.target(env), tracker.current(env)
    rel_pos, _ = tracker.compared(ref, cur)
    s = tracker.ref.end_effectors
    gap = torch.abs(rel_pos[:, s, 2] - cur['body_pos'][:, s, 2])
    return torch.any(gap > float(spec['termination']['support_height']), dim=-1) & tracker.active


def clip_end(env, spec, asset_name='robot'):
    """The episode reached its clip's last frame (a time limit, not a failure); never while a Motion Signals switch
    waits for that end (the switch, not the end, follows)."""
    tracker = state(env, spec, asset_name)
    tracker.tick(env)
    if tracker.director is not None:
        # Each Motion's own end: only a Motion played once that stops there ends the episode.
        return tracker.ended(env) & tracker.director.stop_mask() & tracker.active & ~tracker.director.holding()
    return (tracker.k(env) >= tracker.ref.length[tracker.clip] - 1) & tracker.active


# ------------------------------------------------------------------ independent evaluation (evaluator.METRICS)
def _now(env, asset_name='robot'):
    tracker = state(env, asset_name=asset_name)
    return tracker, tracker.current(env), tracker.target(env)


def joint_pos_error(env, asset_name='robot'):
    """Root-mean-square joint angle distance (rad) from the reference, now."""
    import torch
    _, cur, ref = _now(env, asset_name)
    return torch.sqrt(torch.mean(torch.square(cur['joint_pos'] - ref['joint_pos']), dim=-1))


def anchor_pos_error(env, asset_name='robot'):
    """Distance (m) of the anchor body from the reference anchor in the world, now."""
    import torch
    _, cur, ref = _now(env, asset_name)
    return torch.linalg.norm(cur['anchor_pos'] - ref['anchor_pos'], dim=-1)


def anchor_ori_error(env, asset_name='robot'):
    """Rotation angle (rad) between the anchor body and the reference anchor, now."""
    _, cur, ref = _now(env, asset_name)
    return quat_angle(quat_mul(ref['anchor_quat'], quat_conj(cur['anchor_quat'])))


def body_pos_error(env, asset_name='robot'):
    """Mean distance (m) of the tracked bodies from the reference bodies where they are compared, now."""
    import torch
    tracker, cur, ref = _now(env, asset_name)
    rel_pos, _ = tracker.compared(ref, cur)
    return torch.linalg.norm(rel_pos - cur['body_pos'], dim=-1).mean(-1)


def body_ori_error(env, asset_name='robot'):
    """Mean rotation angle (rad) of the tracked bodies from the reference bodies where they are compared, now."""
    tracker, cur, ref = _now(env, asset_name)
    _, rel_quat = tracker.compared(ref, cur)
    return quat_angle(quat_mul(rel_quat, quat_conj(cur['body_quat']))).mean(-1)


def body_lin_vel_error(env, asset_name='robot'):
    """Mean linear velocity distance (m/s) of the tracked bodies from the reference, in the world, now."""
    import torch
    _, cur, ref = _now(env, asset_name)
    return torch.linalg.norm(ref['body_lin_vel'] - cur['body_lin_vel'], dim=-1).mean(-1)


def body_ang_vel_error(env, asset_name='robot'):
    """Mean angular velocity distance (rad/s) of the tracked bodies from the reference, in the world, now."""
    import torch
    _, cur, ref = _now(env, asset_name)
    return torch.linalg.norm(ref['body_ang_vel'] - cur['body_ang_vel'], dim=-1).mean(-1)


def joint_vel_error(env, asset_name='robot'):
    """Root-mean-square joint speed distance (rad/s) from the reference, now."""
    import torch
    _, cur, ref = _now(env, asset_name)
    return torch.sqrt(torch.mean(torch.square(cur['joint_vel'] - ref['joint_vel']), dim=-1))
