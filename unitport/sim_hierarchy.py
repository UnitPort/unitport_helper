# -*- coding: utf-8 -*-
"""The two-model loop of a hierarchical (Navigation) bundle in the local review (navigation_design.md §4.4 D4).

The upper (policy.onnx) acts every ``rate_div`` lower periods on its own rows: the goal observation and time left
(``policy_hierarchy.GoalRuntime``), its own last raw action (``hierarchy.upper.rows.last_action``), a canvas
velocity-command row if a block names one (zeros at deploy; the Navigation upper reads none) and the robot rows
(``task_nav_proprio`` is built by sim_review's ``raw_frame``). Its action is shaped (``policy_hierarchy.Shaper``) into the frozen lower's command cells. The lower
(policy_lower.onnx, pinned by sha256 in deploy.json ``hierarchy.lower``) acts every period on
``hierarchy.lower.obs_terms`` -- command, its own last action, the trained gait's one-hot, its own gait clock
(``policy_hierarchy.LowerClock``, advanced one lower period after it acts) -- and returns the joint
action, applied for ``hierarchy.lower.decimation`` physics steps. The browser twin is js/training/policy_hierarchy.mjs.
"""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

from .obs_history import TermPost
from .remote_payload.application.training import policy_hierarchy as PH


def load(bundle: Path, deploy: dict) -> Path | None:
    """The lower's deploy copy of a hierarchical bundle, checked against deploy.json; None for a single policy."""
    h = deploy.get('hierarchy')
    if h is None:
        return None
    PH.validate(h)
    PH.check_upper_rows(h, deploy['obs_terms'])
    path = bundle / PH.LOWER_FILE
    try:
        body = path.read_bytes()
    except OSError:
        raise ValueError('hierarchy_lower_missing: %s is not in the bundle; export it again' % PH.LOWER_FILE) from None
    if len(body) != h['lower']['bytes'] or hashlib.sha256(body).hexdigest() != h['lower']['sha256']:
        raise ValueError('hierarchy_lower_mismatch: %s is not the lower policy this bundle pins' % PH.LOWER_FILE)
    return path


def chain_rows(h: dict) -> tuple[set, set]:
    """(upper row names, lower row names) the chain fills itself; every other row is the robot's."""
    up = {h['goal']['row'], h['goal'].get('time_left_row'), *(h['upper'].get('rows') or {}).values()}
    low = set((h['lower'].get('rows') or {}).values())
    return {r for r in up if r}, {r for r in low if r}


class Chain:
    """``control_period()`` runs one upper period; ``physics(action, steps)`` and ``raw_frame(term)`` are the page's."""

    def __init__(self, h: dict, upper_terms: list, upper_session, lower_session, raw_frame, robot):
        import numpy as np
        self.np = np
        self.h, self.raw_frame, self.robot = h, raw_frame, robot
        self.upper_terms, self.lower_terms = upper_terms, h['lower']['obs_terms']
        self.up_posts = [TermPost(t) for t in upper_terms]
        self.low_posts = [TermPost(t) for t in self.lower_terms]
        self.up_dim = sum(p.width for p in self.up_posts)
        if sum(p.width for p in self.low_posts) != h['lower']['obs_dim']:
            raise ValueError('sim: the lower policy rows disagree with its obs_dim; export it again')
        self.upper, self.lower = upper_session, lower_session
        self.up_in, self.up_out = upper_session.get_inputs()[0].name, upper_session.get_outputs()[0].name
        self.low_in, self.low_out = lower_session.get_inputs()[0].name, lower_session.get_outputs()[0].name
        if len(upper_session.get_inputs()) != 1 or len(lower_session.get_inputs()) != 1:
            raise ValueError('sim: a hierarchical bundle chains two feed-forward policies')
        self.shaper = PH.Shaper(h['shaping'])
        self.goal = PH.GoalRuntime(h['goal']['spec'], forward_high=PH.forward_high(h))
        gc = h['lower'].get('gait_clock')
        self.clock = PH.LowerClock(gc) if gc else None
        self.reset()

    def reset(self) -> None:
        np = self.np
        self.shaper.reset()
        self.upper_raw = np.zeros(self.h['upper']['action_dim'], dtype=np.float32)
        self.lower_last = np.zeros(self.h['lower']['action_dim'], dtype=np.float32)
        for p in self.up_posts + self.low_posts:
            p.reset()
        if self.clock is not None:
            self.clock.reset()
        if self.goal.goals and self.goal.sub != 'moving':
            self.goal.set_goals(self.goal.goals, self.robot()['xy'])

    def _assemble(self, terms, posts, width, pick):
        np = self.np
        o = np.zeros(width, dtype=np.float32)
        k = 0
        for t, post in zip(terms, posts):
            v = pick(t)
            v = post.step(self.raw_frame(t) if v is None else v)
            if not np.isfinite(v).all():
                raise ValueError('sim: non-finite observation ' + str(t['name']))
            o[k:k + post.width] = v
            k += post.width
        return o

    def upper_step(self) -> None:
        np, h = self.np, self.h
        if self.goal.current() is None:
            raise ValueError('sim: a Navigation policy needs a goal')
        rows = h['upper'].get('rows') or {}
        enc = self.goal.upper_step(self.robot(), h['upper']['step_dt'])
        pick = lambda t: (enc if t['name'] == h['goal']['row'] else [self.goal.time_left()]
                          if t['name'] == h['goal'].get('time_left_row') else self.upper_raw
                          if t['name'] == rows.get('last_action') else [0.0] * t['dim']
                          if t['name'] == rows.get('command') else None)
        obs = self._assemble(self.upper_terms, self.up_posts, self.up_dim, pick)
        raw = self.upper.run([self.up_out], {self.up_in: obs[None]})[0][0]
        if raw.shape[0] != h['upper']['action_dim'] or not np.isfinite(raw).all():
            raise ValueError('policy_inference_nonfinite')
        self.upper_raw = raw.astype(np.float32)
        self.shaper.step([float(v) for v in self.upper_raw])

    def lower_step(self):
        np, lo = self.np, self.h['lower']
        rows, tm = lo.get('rows') or {}, lo.get('task_mode')
        cmd = self.shaper.command
        pick = lambda t: (cmd if t['name'] == rows.get('command') else self.lower_last
                          if t['name'] == rows.get('last_action') else
                          [1.0 if i == tm['column'] else 0.0 for i in range(t['dim'])]
                          if t['name'] == rows.get('task_mode') else self.clock.values()
                          if t['name'] == rows.get('gait_clock') else self.clock.command()
                          if t['name'] == rows.get('gait_command') else None)
        obs = self._assemble(self.lower_terms, self.low_posts, lo['obs_dim'], pick)
        a = self.lower.run([self.low_out], {self.low_in: obs[None]})[0][0]
        if a.shape[0] != lo['action_dim'] or not np.isfinite(a).all():
            raise ValueError('policy_inference_nonfinite')
        self.lower_last = a.astype(np.float32)
        if self.clock is not None:
            self.clock.tick(lo['step_dt'])
        return self.lower_last

    def control_period(self, physics) -> None:
        """One upper period: the upper once, then ``rate_div`` lower periods of ``lower.decimation`` physics steps."""
        self.upper_step()
        for _ in range(self.h['rate_div']):
            physics(self.lower_step(), self.h['lower']['decimation'])

    def on_message(self, msg: dict) -> None:
        """Goals from the page, world metres: ``goals`` (a route or queue), ``goal`` (appended), ``target``, ``clear``."""
        xy = self.robot()['xy']
        if msg.get('clear'):
            self.goal.goals = []
            self.goal._clear_state()
        if isinstance(msg.get('goals'), list) and msg['goals']:
            self.goal.set_goals(msg['goals'], xy)
        if isinstance(msg.get('goal'), dict):
            self.goal.push_goal(msg['goal'], xy)
        t = msg.get('target')
        if isinstance(t, dict):
            if 'speed_pct' in t:
                speed, ang = self.goal.target_speed(float(t['speed_pct'])), float(t.get('heading') or 0.0)
                t = dict(t, vx=speed * math.cos(ang), vy=speed * math.sin(ang))
            self.goal.set_target(float(t['x']), float(t['y']), float(t.get('vx') or 0.0), float(t.get('vy') or 0.0))

    def state(self) -> dict:
        """What the page shows: goal progress and the processed upper action in % of the lower's full stick."""
        return dict(self.goal.state(), percent=self.shaper.percent(), command=list(self.shaper.command),
                    goals=[dict(g) for g in self.goal.goals])
