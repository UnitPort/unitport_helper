# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0
"""Motion Signals for Mimic: which clip a Mimic item plays, per env, changed in the middle of an episode.

knowledges/project_upgrade_design.md §20.4 (D22). A Mimic item's Motions are listed top first; a Motion is fed by one
clip wired straight to it (chosen by the operator's key) or by one IF, whose rows are branches top first (the order is the priority,
the last may be Otherwise). Of the Motions ready at a step the topmost plays, and its first passing row names the
clip. The compiled form is ``spec['signals']`` (:func:`validate_signals`); a Mimic item no IF feeds has none, and its
runtime behaves exactly as before.

One implementation read by DeepMimic (``task_mimic.py``) and BeyondMimic (``task_tracking.py``):

* :class:`ClipDirector` decides, per env and step, the row in force. Conditions are evaluated by the AMP slot
  evaluator (``motion_signal_runtime.BranchEvaluator``: hold timers, ``not``, all / any, Otherwise, the random
  telegraph that rehearses key / script / api). The motion signals (``ended`` / ``time`` / ``progress``) read the clip
  the item plays. A switch whose row says ``clip_end`` waits for the playing clip's end (it is *pending* until then,
  and a pending switch holds the clip-end termination off); ``now`` switches at once.
* :class:`Reanchor` carries a switched clip to where the reference stood: the new clip's first anchor frame is turned
  about z and moved in x / y onto the snapshot of the reference at the switch (its height stays the clip's own), and
  for ``blend_s`` the reference cross-fades from that snapshot (positions, velocities and joints linearly, rotations by
  slerp), the weight taken per look-ahead frame so every future-frame row stays consistent.
* At an episode start the clip is still drawn over every clip (RSI coverage); :meth:`ClipDirector.seed` then makes the
  rehearsed bits agree with it: the bits of the branch that delivers the drawn clip are set, those of every branch
  above it cleared.
* Each Motion carries its own playback (project_upgrade_design.md §20.10): ``loop`` wraps its clip; a Motion played
  once ends by its ``end`` (``stop``: the clip-end termination; ``idle``: back to the idle pose). ``homing`` trains the
  way home and out again: a Homing Motion whose conditions stop holding while nothing else is ready goes to the idle
  pose from whatever frame it was at, and from idle a Motion is entered at its first frame. The idle pose is one more
  track after the bound clips (:func:`needs_idle`), entered and left by the same re-anchored cross-fade; leaving it
  needs a Motion that was not ready at some step since idle began (a Motion that never stops holding cannot pull the
  robot straight back out of the pose it just reached).
* A Motion with no IF is the operator's choice in the simulator and on the robot (a key picks it). Training never
  switches into one from another Motion (each is its own sub-task, entered only at an episode start); a Homing one is
  rehearsed by a random press: pressed in the idle pose it starts at its first frame, released it goes home from
  wherever it is (PRESS_S / RELEASE_S).

The runtimes tick the director lazily, once per env step, at the first state access after physics (the terminations
come first, so the clip-end termination sees the switch decision), and only for envs this item trains whose episode
has run at least one step. Quaternions are (x, y, z, w).
"""

from __future__ import annotations

import math
import re

from .reference_clips import heading_quat, quat_conj, quat_mul, quat_rotate, quat_rotate_inverse, slerp, t as _t
from . import motion_signal_runtime as _msr

SPEC_KEY = 'signals'
VERSION = 1
#: The condition kinds a Mimic IF may use (deepmimic@1 / tracking@1 consumes.motion.motion_signals.gates).
GATES = ('sensor', 'posture', 'motion', 'random', 'key', 'script', 'api')
#: Signal columns the director hands the evaluator: the AMP evaluator's global columns (the command column reads 0:
#: a Mimic IF has no command gate); its per-IF motion columns are this module's (the clip the item plays).
GLOBAL_SIGNALS = _msr.GLOBAL_SIGNALS
HEIGHT_SCANNER = 'height_scanner'
_MOTION_ID = re.compile(r'^m[0-9]{1,4}$')
_IF_ID = re.compile(r'^if[0-9]{1,4}$')
_NOW = {'at': 'now', 'blend_s': 0.0}
#: Per-Motion playback keys (§20.10): every one optional, absent = played once.
MOTION_FLAGS = ('loop', 'end', 'homing')
#: How a Motion played once may end; ``next`` is declared by no Mimic method.
FLOW_AFTER = ('idle', 'stop')
#: Seconds the idle track lasts (one pose held; the length only gives the start draw a few frames).
IDLE_S = 1.0
#: Fade (s) of a Homing Motion back to idle when its own end is not Idle.
HOMING_BLEND_S = 1.0
#: Seconds a rehearsed press of a Homing Motion with no IF is held (the clip lengths, ``telegraph_s``, cap it) and
#: released: the release lands anywhere in the Motion, the idle pose holds a moment before the next press.
PRESS_MIN_S = 0.2
RELEASE_S = (0.5, 2.0)
_DOWN = (0.0, 0.0, -1.0)


def _num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _index(value, count):
    return isinstance(value, int) and not isinstance(value, bool) and 0 <= value < count


# ------------------------------------------------------------------ the compiled form
def validate_signals(signals, clip_count):
    """``spec['signals']``: ``{version, motions, telegraph_s}``; raises ValueError naming the malformed part.

    ``motions`` top first, each ``{id, clip}`` (a clip index wired straight) or ``{id, if, rows}``; a row is
    ``{row, clip, switch, when?, conds?, else?}`` with ``row`` its position in the IF and ``clip`` an index into
    ``spec['clips']``. ``telegraph_s`` = [lo, hi] seconds between two re-draws of a rehearsed key / script bit."""
    if not isinstance(signals, dict) or set(signals) != {'version', 'motions', 'telegraph_s'}:
        raise ValueError('mimic_signals_invalid: the signals block needs exactly version, motions and telegraph_s')
    if signals['version'] != VERSION:
        raise ValueError('mimic_signals_invalid: unknown signals version ' + repr(signals['version']))
    tel = signals['telegraph_s']
    if not (isinstance(tel, list) and len(tel) == 2 and all(_num(v) for v in tel) and 0 < tel[0] <= tel[1]):
        raise ValueError('mimic_signals_invalid: telegraph_s must be an ordered pair of positive seconds')
    motions = signals['motions']
    if not isinstance(motions, list) or not motions:
        raise ValueError('mimic_signals_invalid: the signals block lists no Motion')
    seen, fids, fed, played = set(), set(), False, set()
    for m in motions:
        if not isinstance(m, dict) or not isinstance(m.get('id'), str) or not _MOTION_ID.match(m['id']):
            raise ValueError('mimic_signals_invalid: every Motion needs an id mN')
        if m['id'] in seen:
            raise ValueError('mimic_signals_invalid: Motion ' + m['id'] + ' is listed twice')
        seen.add(m['id'])
        _check_flags(m)
        keys = set(m) - set(MOTION_FLAGS)
        if keys == {'id', 'clip'}:
            if not _index(m['clip'], clip_count):
                raise ValueError('msig_clip_unbound: Motion ' + m['id'] + ' plays a clip the item does not bind')
            played.add(m['clip'])
            continue
        if keys != {'id', 'if', 'rows'} or not isinstance(m['if'], str) or not _IF_ID.match(m['if']):
            raise ValueError('mimic_signals_invalid: Motion ' + m['id'] + ' needs a clip or one IF with its rows')
        if m['if'] in fids:
            raise ValueError('mimic_signals_invalid: ' + m['if'] + ' feeds two Motions')
        fids.add(m['if'])
        rows = m['rows']
        if not isinstance(rows, list) or not rows:
            raise ValueError('mimic_signals_invalid: ' + m['if'] + ' has no row')
        last = -1
        for r in rows:
            if not isinstance(r, dict) or not (isinstance(r.get('row'), int) and not isinstance(r['row'], bool)) \
                    or r['row'] <= last:
                raise ValueError('mimic_signals_invalid: ' + m['if'] + ' rows must keep their IF order')
            last = r['row']
            if not _index(r.get('clip'), clip_count):
                raise ValueError(f"msig_clip_unbound: {m['if']} row {r['row'] + 1} passes a clip the item does not bind")
            played.add(r['clip'])
            if not set(r) <= {'row', 'clip', 'switch', 'when', 'conds', 'else'}:
                raise ValueError('mimic_signals_invalid: ' + m['if'] + ' row carries unknown fields')
            for c in (r.get('conds') or []):
                if not isinstance(c, dict) or c.get('kind') not in GATES:
                    raise ValueError(f"mimic_signals_invalid: {m['if']} uses a condition Mimic cannot read: "
                                     + repr((c or {}).get('kind') if isinstance(c, dict) else c))
        _msr.validate_table({'ifs': [{'id': m['if'], 'rows': rows}]})
        fed = True
    if not fed and not any(k in m for m in motions for k in MOTION_FLAGS):
        raise ValueError('mimic_signals_invalid: no IF feeds a Motion and no Motion sets its own playback')
    idle = [k for k in range(clip_count) if k not in played]
    if idle:
        # An episode starts on any bound clip (ClipDirector.seed), so a clip no Motion plays could not start one.
        raise ValueError(f'msig_clip_unplayed: bound clip {idle[0] + 1} is played by no Motion')
    return signals


def _check_flags(m):
    loop, home, end = m.get('loop', False), m.get('homing', False), m.get('end')
    if not isinstance(loop, bool) or not isinstance(home, bool):
        raise ValueError('mimic_signals_invalid: Motion ' + m['id'] + ' loop and homing must be true or false')
    if end is None:
        return
    if loop:
        raise ValueError('mimic_signals_invalid: Motion ' + m['id'] + ' loops, so it has no end')
    if not isinstance(end, dict) or end.get('after') not in FLOW_AFTER:
        raise ValueError('mimic_signals_invalid: Motion ' + m['id'] + ' end must be idle or stop')
    if end['after'] == 'idle' and not (_num(end.get('blend_s')) and 0 <= end['blend_s'] <= 5):
        raise ValueError('mimic_signals_invalid: Motion ' + m['id'] + ' needs a return of 0 to 5 seconds')


def flags(m):
    """One Motion's playback: (loop, homing, ends at idle, stops at its end, fade seconds back to idle). A Motion played
    once without an end stops at it."""
    loop = bool(m.get('loop'))
    end = m.get('end') or {}
    idle = not loop and end.get('after') == 'idle'
    back = float(end['blend_s']) if idle else HOMING_BLEND_S
    return loop, bool(m.get('homing')), idle, not loop and not idle, back


def needs_idle(signals):
    """Whether the idle pose is a track of its own: a Homing Motion, or a Motion played once that ends at idle."""
    return any(flags(m)[1] or flags(m)[2] for m in signals['motions'])


def homing(signals):
    return any(flags(m)[1] for m in signals['motions'])


def loop_clips(signals):
    """The clip indices a looping Motion can pass (their last frame must meet the first)."""
    return {e['clip'] for e in entries(signals) if e['loop']}


def entries(signals):
    """Every place a clip can come from, top first: ``[{motion, row, clip, at_end, blend_s, loop, homing, idle_end,
    stop, back_s}]`` (a straight clip is one entry with row 0). The position in this list is the priority."""
    out = []
    for i, m in enumerate(signals['motions']):
        loop, home, idle, stop, back = flags(m)
        own = dict(loop=loop, homing=home, idle_end=idle, stop=stop, back_s=back)
        if 'clip' in m:
            out.append(dict(own, motion=i, row=0, clip=int(m['clip']), at_end=False, blend_s=0.0))
            continue
        for k, r in enumerate(m['rows']):
            out.append(dict(own, motion=i, row=k, clip=int(r['clip']), at_end=r['switch']['at'] == 'clip_end',
                            blend_s=float(r['switch']['blend_s'])))
    return out


def clips_used(signals):
    """The distinct clip indices the signals can pass, in first-use order."""
    out = []
    for e in entries(signals):
        if e['clip'] not in out:
            out.append(e['clip'])
    return out


def uses_scan(signals):
    """Whether a condition reads the height scan ahead (the policy then needs a height scanner)."""
    return any(c.get('kind') == 'sensor' for m in signals['motions'] for r in m.get('rows', [])
               for c in (r.get('conds') or []))


def oracle_table(signals):
    """The AMP evaluator's table that answers 'which row passes': one IF per Motion, every switch at once (the
    director applies the rows' own switches), a straight clip an Otherwise row."""
    ifs = []
    for i, m in enumerate(signals['motions']):
        if 'clip' in m:
            rows = [{'else': True, 'switch': dict(_NOW)}]
        else:
            rows = [dict({k: v for k, v in r.items() if k in ('when', 'conds', 'else')}, switch=dict(_NOW))
                    for r in m['rows']]
        ifs.append({'id': 'm' + str(i), 'rows': rows})
    return {'ifs': ifs}


# ------------------------------------------------------------------ the director
def _oracle_class():
    class _Oracle(_msr.BranchEvaluator):
        """The AMP evaluator whose motion columns read the clip the item plays (set before every step)."""
        played = None

        def motion_signals(self):
            return self.played.repeat(1, len(self.if_ids))

    return _Oracle


class ClipDirector:
    """The row in force of one Mimic item, per env: ``cur`` (an index into :func:`entries`, or :attr:`idle` for the
    idle pose), ``pending`` (a clip-end switch is waiting) and ``switches`` (how many switches the episode made).
    ``idle_clip`` is the idle track's clip index (``clip_count``) when :func:`needs_idle`, else None."""

    def __init__(self, signals, num_envs, device, dt, clip_count, generator=None):
        import torch
        validate_signals(signals, clip_count)
        self.signals = signals
        self.n = int(num_envs)
        self.device = device
        self.dt = float(dt)
        self.scan = uses_scan(signals)
        rows = entries(signals)
        self.entries = rows
        self.oracle = _oracle_class()(oracle_table(signals), self.n, device, self.dt,
                                      telegraph_s=tuple(signals['telegraph_s']), generator=generator)
        self.oracle.needs_clip_s = False
        self.oracle.played = torch.zeros((self.n, 3), device=device)
        n_m = len(signals['motions'])
        self.lookup = torch.full((n_m, self.oracle.rmax), -1, dtype=torch.long, device=device)
        for f, e in enumerate(rows):
            self.lookup[e['motion'], e['row']] = f
        self.has_idle = needs_idle(signals)
        self.homing = homing(signals)
        self.idle = len(rows) if self.has_idle else -1
        self.idle_clip = int(clip_count) if self.has_idle else None
        tail = [dict(motion=-1, clip=int(clip_count), at_end=False, blend_s=0.0, loop=False, homing=False,
                     idle_end=False, stop=False, back_s=0.0)] if self.has_idle else []
        every = rows + tail

        def col(key, dtype):
            return torch.tensor([e[key] for e in every], dtype=dtype, device=device)
        self.clip_of = col('clip', torch.long)
        self.at_end = col('at_end', torch.bool)
        self.blend_s = col('blend_s', torch.float32)
        self.loop_e, self.homing_e = col('loop', torch.bool), col('homing', torch.bool)
        self.idle_end_e, self.stop_e = col('idle_end', torch.bool), col('stop', torch.bool)
        self.back_s = col('back_s', torch.float32)
        self.motion_of = col('motion', torch.long)
        self.armed = torch.zeros((self.n, n_m), dtype=torch.bool, device=device)
        # Motions with no IF: never ready, except a Homing one through its rehearsed press, and only from idle.
        straight = [('clip' in m) for m in signals['motions']]
        self.straight = torch.tensor(straight, dtype=torch.bool, device=device)
        self.pressable = torch.tensor([s and flags(m)[1] for s, m in zip(straight, signals['motions'])],
                                      dtype=torch.bool, device=device)
        self.press = torch.zeros((self.n, n_m), dtype=torch.bool, device=device)
        self.press_t = torch.zeros((self.n, n_m), device=device)
        self.generator = generator
        self.press_hi = max(PRESS_MIN_S, float(signals['telegraph_s'][1]))
        # The oracle's flat rows are these entries in the same order (one IF per Motion, rows in order).
        if self.oracle.n_rows != len(rows):
            raise ValueError('mimic_signals_invalid: the evaluator and the director disagree on the rows')
        self.tel_row = self.oracle.m_tel.argmax(dim=1) if self.oracle.m_tel.shape[0] else torch.zeros(0, dtype=torch.long)
        self.cur = torch.zeros(self.n, dtype=torch.long, device=device)
        self.pending = torch.zeros(self.n, dtype=torch.bool, device=device)
        self.switches = torch.zeros(self.n, device=device)

    def seed(self, ids, clips):
        """A new episode on the drawn ``clips``: the entry that delivers each one becomes the row in force (the topmost
        when several do), timers clear, and the rehearsed bits agree with it (that row's set, every row above it
        cleared; the others keep their fresh random draw)."""
        import torch
        if int(ids.numel()) == 0:
            return
        self.oracle.reset(ids)
        match = self.clip_of.unsqueeze(0) == clips.unsqueeze(1)
        if not bool(match.any(dim=1).all()):
            raise ValueError('mimic_signals_invalid: an episode drew a clip no Motion plays')
        f = torch.argmax(match.to(torch.int8), dim=1)
        self.cur[ids] = f
        self.pending[ids] = False
        self.switches[ids] = 0.0
        self.armed[ids] = False
        # the Motion an episode starts in is held down; the others are up, each with a fresh timer
        held = self.motion_of[f].unsqueeze(1) == torch.arange(self.press.shape[1], device=self.device).unsqueeze(0)
        self.press[ids] = held & self.pressable.unsqueeze(0)
        self.press_t[ids] = self._draw(self.press[ids])
        if self.tel_row.numel():
            rows = self.tel_row.unsqueeze(0)
            mine, above = rows == f.unsqueeze(1), rows < f.unsqueeze(1)
            neg = self.oracle.tel_not.unsqueeze(0)
            bits = self.oracle.bits[ids]
            bits = torch.where(mine, ~neg, torch.where(above, neg, bits))
            self.oracle.bits[ids] = bits

    def tick(self, global_signals, played, ended, mask):
        """One control step. ``played`` (N, 3): ended (0/1), time (s), progress (0-1) of the clip each env plays;
        ``ended``: the playing clip reached its end (the clip-end termination's own rule); ``mask``: the envs this
        item trains whose episode has run. Returns (switch now, its clip, its blend seconds), each per env."""
        import torch
        self.oracle.played = played.to(torch.float32)
        cand = self.oracle.step(global_signals)
        idle = self.idle_mask()
        if bool(self.straight.any()):
            self._rehearse(mask)
            pressed = self.press & idle.unsqueeze(1)
            cand = torch.where(self.straight.unsqueeze(0), torch.where(pressed, torch.zeros_like(cand), torch.full_like(cand, -1)), cand)
        ready = cand >= 0
        if self.has_idle:
            self.armed = self.armed | ~ready
            ready = torch.where(idle.unsqueeze(1), ready & self.armed, ready)
        has = ready.any(dim=1)
        m_star = torch.argmax(ready.to(torch.int8), dim=1)
        k_star = cand.gather(1, m_star.unsqueeze(1)).squeeze(1).clamp_min(0)
        pick = self.lookup[m_star, k_star]
        tgt = torch.where(has, pick, self.cur)
        blend = self.blend_s[tgt]
        if self.has_idle:
            # still chosen: its IF row passes, or (no IF) its key is still down
            held = torch.where(self.straight.unsqueeze(0), self.press, cand >= 0)
            own = held.gather(1, self.motion_of[self.cur].clamp_min(0).unsqueeze(1)).squeeze(1)
            home = ~idle & self.homing_e[self.cur] & ~own & ~has
            finish = ~idle & self.idle_end_e[self.cur] & ended & ~(has & (pick != self.cur))
            back = home | finish
            tgt = torch.where(back, torch.full_like(tgt, self.idle), tgt)
            blend = torch.where(back, self.back_s[self.cur], blend)
        change = mask & (tgt != self.cur)
        same = change & (self.clip_of[tgt] == self.clip_of[self.cur])
        real = change & ~same
        wait = real & self.at_end[tgt] & ~ended & ~idle  # the idle pose has no clip to finish: a clip-end switch goes at once
        do = real & ~wait
        self.pending = torch.where(mask, wait, self.pending)
        if self.has_idle:
            enter = do & (tgt == self.idle)
            self.armed = torch.where(enter.unsqueeze(1), cand < 0, self.armed)
        self.cur = torch.where(do | same, tgt, self.cur)
        self.switches = self.switches + do.to(self.switches.dtype)
        return do, self.clip_of[tgt], blend

    def _draw(self, pressed):
        """Fresh timers (s): a press lasts PRESS_MIN_S up to the longest clip, a release RELEASE_S."""
        import torch
        u = torch.rand(pressed.shape, device=self.device, generator=self.generator)
        down = PRESS_MIN_S + u * (self.press_hi - PRESS_MIN_S)
        up = RELEASE_S[0] + u * (RELEASE_S[1] - RELEASE_S[0])
        return torch.where(pressed, down, up)

    def _rehearse(self, mask):
        """Advance the rehearsed presses of the envs that run: a timer that runs out flips its key."""
        import torch
        live = mask.unsqueeze(1) & self.pressable.unsqueeze(0)
        self.press_t = torch.where(live, self.press_t - self.dt, self.press_t)
        flip = live & (self.press_t <= 0)
        if bool(flip.any()):
            self.press = torch.where(flip, ~self.press, self.press)
            self.press_t = torch.where(flip, self._draw(self.press), self.press_t)

    def idle_mask(self):
        """Envs holding the idle pose."""
        import torch
        if not self.has_idle:
            return torch.zeros(self.n, dtype=torch.bool, device=self.device)
        return self.cur == self.idle

    def loop_mask(self):
        """Envs whose playing Motion loops its clip."""
        return self.loop_e[self.cur]

    def stop_mask(self):
        """Envs whose playing Motion is played once and stops at its end (the clip-end termination applies)."""
        return self.stop_e[self.cur]

    def idle_share(self):
        """The share of episodes that start in the idle pose: one track among the bound clips when a Motion homes."""
        return 1.0 / float(self.idle_clip + 1) if self.homing else 0.0

    def holding(self):
        """Envs whose clip-end termination is held off: a switch is waiting for the clip's end."""
        return self.pending


def practice_generator(env, device):
    """A fixed-seed generator for an evaluation env (a deterministic rehearsal schedule), else None."""
    if not getattr(env, '_unitport_eval', False):
        return None
    import torch
    gen = torch.Generator(device=str(device))
    gen.manual_seed(0)
    return gen


# ------------------------------------------------------------------ signals read from the simulator
class SignalReader:
    """The global signal columns of one env batch (GLOBAL_SIGNALS order): the height scan ahead when an IF reads it,
    the base's posture, and 0 for the command (a Mimic IF has no command gate)."""

    def __init__(self, scan, asset_name='robot'):
        self.scan = bool(scan)
        self.asset_name = asset_name
        self.grid = None

    def _scanner(self, env):
        sensors = getattr(env.scene, 'sensors', None) or {}
        try:
            scanner = sensors[HEIGHT_SCANNER]
        except (KeyError, TypeError):
            scanner = None
        if scanner is None:
            raise RuntimeError('msig_signal_unobserved: an IF reads the height scan ahead, and the scene has no '
                               'height scanner. Turn on a grid scan in Sensors that feeds the policy.')
        if self.grid is None:
            starts = _t(scanner.ray_starts)
            xy = (starts[0, :, :2] if starts.dim() == 3 else starts[:, :2]).float()
            pattern = getattr(getattr(scanner, 'cfg', None), 'pattern_cfg', None)
            size, res = getattr(pattern, 'size', None), getattr(pattern, 'resolution', None)
            if size is None or not _num(res):
                raise RuntimeError('msig_signal_unobserved: the height scanner is not a grid; its rows ahead are unknown')
            self.grid = (xy, (float(size[0]), float(size[1])), float(res))
        return scanner

    def read(self, env):
        import torch
        from application.training.isaac_lab import il_compat as _ilc
        n = int(env.num_envs)
        out = torch.zeros((n, len(GLOBAL_SIGNALS)), device=env.device)
        asset = env.scene[self.asset_name]
        ground = None
        if self.scan:
            scanner = self._scanner(env)
            xy, size, res = self.grid
            z = _t(scanner.data.ray_hits_w)[..., 2].float()
            out[:, 0:3] = _msr.height_scan_signals(xy, z, size, res)
            ground = _msr.ground_under(xy, z, size, res)
        if ground is None:
            ground = _t(env.scene.env_origins)[:, 2]
        quat = _ilc.root_quat_w(asset)
        down = torch.tensor(_DOWN, dtype=quat.dtype, device=quat.device).expand(quat.shape[0], 3)
        gravity_b = quat_rotate_inverse(quat, down)
        out[:, 3:6] = _msr.posture_signals(gravity_b.float(), _t(asset.data.root_pos_w)[:, 2] - ground)
        return out


# ------------------------------------------------------------------ re-anchoring and the cross-fade
def reanchor(prev_pos, prev_quat, new_pos, new_quat):
    """(turn, shift) carrying a clip whose anchor starts at (new_pos, new_quat) onto the reference anchor
    (prev_pos, prev_quat): turn = heading(prev) * heading(new)^-1 (about z only), shift = prev - turn * new in x / y
    and 0 in z (the clip keeps its own height). Positions are env-local."""
    turn = quat_mul(heading_quat(prev_quat), quat_conj(heading_quat(new_quat)))
    shift = prev_pos - quat_rotate(turn, new_pos)
    shift[..., 2] = 0.0
    return turn, shift


def blend_weight(kk, steps):
    """The new clip's share at clip-local step ``kk`` of a fade ``steps`` long (0 = no fade: always 1)."""
    import torch
    on = steps > 0
    w = kk.float() / torch.where(on, steps, torch.ones_like(steps)).float()
    return torch.where(on, w.clamp(0.0, 1.0), torch.ones_like(w))


def _expand(x, like):
    while x.dim() < like.dim():
        x = x.unsqueeze(-1)
    return x


def mix(kind, old, new, w):
    """One reference field at the new clip's share ``w`` (per env): rotations by slerp, everything else linearly."""
    w = _expand(w.to(new.dtype), new)
    if kind == 'quat':
        return slerp(old, new, w)
    return old * (1.0 - w) + new * w


def carry(kind, turn, shift, value):
    """One env-local reference field carried by (turn, shift): positions turn and move, rotations and velocities
    turn, joints stay."""
    if kind == 'plain':
        return value
    lead = turn
    while lead.dim() < value.dim():
        lead = lead.unsqueeze(-2)
    lead = lead.expand(*value.shape[:-1], 4)
    if kind == 'quat':
        return quat_mul(lead, value)
    out = quat_rotate(lead, value)
    if kind == 'pos':
        move = shift
        while move.dim() < value.dim():
            move = move.unsqueeze(-2)
        out = out + move
    return out


class Reanchor:
    """Per-env (turn, shift) and the cross-fade snapshot of one reference runtime.

    ``layout`` = {field: 'pos' | 'quat' | 'vec' | 'plain'} of the env-local reference dict; ``anchor`` = the
    (position, rotation) fields the clip is re-anchored by."""

    def __init__(self, num_envs, device, layout, anchor):
        import torch
        self.layout = dict(layout)
        self.anchor = tuple(anchor)
        n = int(num_envs)
        self.turn = torch.zeros((n, 4), device=device)
        self.turn[:, 3] = 1.0
        self.shift = torch.zeros((n, 3), device=device)
        self.steps = torch.zeros(n, dtype=torch.long, device=device)
        self.snap = None

    def reset(self, ids):
        self.turn[ids] = 0.0
        self.turn[ids, 3] = 1.0
        self.shift[ids] = 0.0
        self.steps[ids] = 0

    def switch(self, ids, snapshot, new_pos, new_quat, steps):
        """Envs ``ids`` start a clip whose anchor's first frame is (new_pos, new_quat), fading over ``steps`` from
        ``snapshot`` (the env-local reference at the switch, rows of ``ids``)."""
        import torch
        pk, qk = self.anchor
        turn, shift = reanchor(snapshot[pk], snapshot[qk], new_pos, new_quat)
        self.turn[ids] = turn
        self.shift[ids] = shift
        self.steps[ids] = steps
        if self.snap is None:
            self.snap = {key: torch.zeros((self.turn.shape[0],) + tuple(value.shape[1:]), dtype=value.dtype,
                                          device=value.device) for key, value in snapshot.items()}
            for key in self.snap:
                if self.layout[key] == 'quat':
                    self.snap[key][..., 3] = 1.0
        for key, value in snapshot.items():
            self.snap[key][ids] = value

    def apply(self, ref, kk):
        """The env-local reference ``ref`` (every env) carried by each env's (turn, shift) and faded from its
        snapshot at clip-local step ``kk``."""
        out = {key: carry(self.layout[key], self.turn, self.shift, value) for key, value in ref.items()}
        if self.snap is None or not bool((self.steps > 0).any()):
            return out
        w = blend_weight(kk, self.steps)
        if not bool((w < 1.0).any()):
            return out
        return {key: mix(self.layout[key], self.snap[key], value, w) for key, value in out.items()}
