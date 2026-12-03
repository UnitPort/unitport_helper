# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0
"""Motion Signals at training time: which clip an IF-fed AMP motion slot uses, per env, every step.

knowledges/project_upgrade_design.md §20.4 (D22). An IF decides only which clip one motion slot uses at
this moment: its rows are branches top first (the order is the priority), the last may be Otherwise, and
each row's ``switch`` says how the slot changes to that row's clip (``now`` or at ``clip_end``, cross-faded
over ``blend_s``). The compile turns every row into its own routed AMP reference
(``<item>#<slot>~<row>``); this module keeps, per env and per IF, the row in force, the row it is
fading out of and how far the fade has come, and ``tag_router._route_branches`` swaps a slot's tag for
the branch tag after the slot is resolved.

Signals (one column each, per env):

* sensor - ``height_scan.unevenness_ahead`` / ``step_ahead`` (m) and ``slope_ahead`` (deg), from the
  scene's ``height_scanner`` exactly as protocol/training_contract/vocab/sensor_repr@1.json
  ``derived_signals`` defines them;
* posture - ``fallen`` (1 when the body is tilted past ``FALLEN_TILT_DEG``, else 0), ``tilt`` (deg from
  upright) and ``height`` (m of the base above the ground under it);
* command - the velocity command's largest share of stick travel over its channels: a Push channel is
  travel already, a Cruise channel is divided by its reference scale (the scales the compile derives with
  ``idle_neutral.physical_bands``, the one place a stick share becomes physical units);
* motion - per IF, about the clip the slot plays: ``time`` in it (s), ``progress`` (time / clip length)
  and ``ended`` (1 once the clip has played through).

Conditions compare a signal (``op`` above | below ``v``) and count once the comparison has held for
``for_s`` without a break; ``not`` inverts. ``random`` holds on a fresh draw every ``every_s``. The
sources that exist only when the policy runs (``key``, ``script``, ``api``) are rehearsed as a random
telegraph: each bit is re-drawn every ``every_s`` (api) or on the command's resample clock (key, script),
and the row in force of every IF that uses one is a one-hot in the policy observation
(:meth:`BranchEvaluator.deploy_onehot`), so the deployed policy reads the branch it is told.

Pure Python + torch; the Isaac Lab command term is assembled in the generated env cfg from
:class:`MotionSignalsTermMixin`, so everything here runs on stub tensors.
"""

from __future__ import annotations

import math

KINDS_SIM = ("sensor", "posture", "command", "motion")
KINDS_TELEGRAPH = ("random", "key", "script", "api")
KINDS_DEPLOY = ("key", "script", "api")
SENSOR_SIGNALS = ("height_scan.unevenness_ahead", "height_scan.step_ahead", "height_scan.slope_ahead")
POSTURE_SIGNALS = ("fallen", "tilt", "height")
MOTION_SIGNALS = ("ended", "time", "progress")
BOOLEAN_SIGNALS = ("fallen", "ended")
SWITCH_AT = ("now", "clip_end")
#: Global signal columns, in this order; each IF then owns three motion columns (MOTION_SIGNALS order).
GLOBAL_SIGNALS = SENSOR_SIGNALS + POSTURE_SIGNALS + ("command",)
#: The tilt past which a body counts as fallen; the Recovery task's own threshold (task_recovery.FALLEN_TILT).
FALLEN_TILT_DEG = 60.0
NO_ROW = -1
_EPS = 1e-6


def _num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_table(table):
    """The branch table the compile emits (``ifs``: ``[{id, rows}]``); raises ValueError on any malformed part."""
    if not isinstance(table, dict) or not isinstance(table.get("ifs"), list) or not table["ifs"]:
        raise ValueError("motion signals: the branch table needs a non-empty 'ifs' list")
    seen = set()
    for f in table["ifs"]:
        if not isinstance(f, dict) or not isinstance(f.get("id"), str) or not f["id"]:
            raise ValueError("motion signals: every IF needs an id")
        if f["id"] in seen:
            raise ValueError(f"motion signals: IF {f['id']!r} is listed twice")
        seen.add(f["id"])
        rows = f.get("rows")
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"motion signals: IF {f['id']!r} has no rows")
        for k, r in enumerate(rows):
            where = f"IF {f['id']!r} row {k}"
            if not isinstance(r, dict):
                raise ValueError(f"motion signals: {where} is not an object")
            sw = r.get("switch")
            if not isinstance(sw, dict) or sw.get("at") not in SWITCH_AT or not _num(sw.get("blend_s")) \
                    or not 0 <= sw["blend_s"] <= 5:
                raise ValueError(f"motion signals: {where} needs switch {{at: now|clip_end, blend_s: 0..5}}")
            if r.get("else"):
                if k != len(rows) - 1:
                    raise ValueError(f"motion signals: {where} is Otherwise but not the last row")
                if r.get("conds"):
                    raise ValueError(f"motion signals: {where} is Otherwise and carries conditions")
                continue
            if r.get("when", "all") not in ("all", "any"):
                raise ValueError(f"motion signals: {where} when must be all or any")
            conds = r.get("conds")
            if not isinstance(conds, list) or not conds:
                raise ValueError(f"motion signals: {where} has no condition and is not Otherwise")
            for c in conds:
                _validate_cond(c, where)
    return table


def _validate_cond(c, where):
    if not isinstance(c, dict):
        raise ValueError(f"motion signals: {where} has a condition that is not an object")
    kind = c.get("kind")
    if kind in KINDS_SIM:
        signal = c.get("signal")
        allowed = {"sensor": SENSOR_SIGNALS, "posture": POSTURE_SIGNALS, "motion": MOTION_SIGNALS}.get(kind)
        if allowed is not None and signal not in allowed:
            raise ValueError(f"motion signals: {where} {kind} signal {signal!r} is not one of {list(allowed)}")
        boolean = signal in BOOLEAN_SIGNALS
        if c.get("op", "above" if boolean else None) not in ("above", "below"):
            raise ValueError(f"motion signals: {where} {kind} needs op above or below")
        if not boolean and not _num(c.get("v")):
            raise ValueError(f"motion signals: {where} {kind} {signal or ''} needs a number to compare")
        if "for_s" in c and (not _num(c["for_s"]) or not 0 <= c["for_s"] <= 60):
            raise ValueError(f"motion signals: {where} for_s must be 0..60 s")
    elif kind in ("random", "api"):
        if not _num(c.get("every_s")) or not 0.5 <= c["every_s"] <= 600:
            raise ValueError(f"motion signals: {where} {kind} needs every_s 0.5..600 s")
    elif kind == "key":
        if c.get("latch", "press") not in ("press", "hold"):
            raise ValueError(f"motion signals: {where} key latch must be press or hold")
    elif kind != "script":
        raise ValueError(f"motion signals: {where} has an unknown condition kind {kind!r}")


def uses_deploy(f):
    """Whether one IF (``{id, rows}``) holds a condition only the running policy can read."""
    return any(c.get("kind") in KINDS_DEPLOY for r in f.get("rows", []) for c in (r.get("conds") or []))


def uses_sensor(table):
    return any(c.get("kind") == "sensor" for f in table.get("ifs", []) for r in f.get("rows", [])
               for c in (r.get("conds") or []))


def deploy_layout(table):
    """``[(if id, rows)]`` of the IFs whose row in force is observed, in table order (the obs term's layout)."""
    return [(f["id"], len(f["rows"])) for f in table.get("ifs", []) if uses_deploy(f)]


def deploy_dim(table):
    return int(sum(n for _, n in deploy_layout(table)))


# ── signals ────────────────────────────────────────────────────────────────────────────────────────────


def scan_regions(xy, size, resolution):
    """(ahead, under) boolean masks over the grid rays, from each ray's yaw-frame offset ``xy`` (R, 2).

    ahead = 0 < x <= size_x / 2 and |y| <= size_y / 2; under = |x|, |y| <= res / 2 (sensor_repr@1). A grid
    with no ray inside the under cell takes the rays nearest the base instead.
    """
    import torch

    sx, sy = float(size[0]), float(size[1])
    half = 0.5 * float(resolution) + _EPS
    x, y = xy[:, 0], xy[:, 1]
    ahead = (x > _EPS) & (x <= 0.5 * sx + _EPS) & (y.abs() <= 0.5 * sy + _EPS)
    under = (x.abs() <= half) & (y.abs() <= half)
    if not bool(under.any()):
        d = x.abs() + y.abs()
        under = d <= d.min() + _EPS
    if not bool(ahead.any()):
        raise ValueError("motion signals: the height scanner has no ray ahead of the base")
    return ahead, under


def height_scan_signals(xy, z, size, resolution):
    """(N, 3): unevenness_ahead, step_ahead (m), slope_ahead (deg) from ray hit heights ``z`` (N, R).

    A ray with no finite hit takes the lowest finite height of its env (a drop reads as low ground);
    an env with no finite hit at all reads 0 on every signal.
    """
    import torch

    ahead, under = scan_regions(xy, size, resolution)
    finite = torch.isfinite(z)
    big = torch.finfo(z.dtype).max
    low = torch.where(finite, z, torch.full_like(z, big)).min(dim=1, keepdim=True).values
    none = ~finite.any(dim=1, keepdim=True)
    low = torch.where(none, torch.zeros_like(low), low)
    z = torch.where(finite, z, low.expand_as(z))
    za = z[:, ahead]
    g = z[:, under].mean(dim=1)
    top = za.max(dim=1).values
    uneven = top - za.min(dim=1).values
    step = top - g
    xa = xy[ahead, 0].to(z.dtype)
    xc = xa - xa.mean()
    den = float((xc * xc).sum())
    if den > _EPS:
        slope = torch.rad2deg(torch.atan((xc.unsqueeze(0) * (za - za.mean(dim=1, keepdim=True))).sum(dim=1) / den))
    else:
        slope = torch.zeros_like(step)
    out = torch.stack([uneven, step, slope], dim=1)
    return torch.where(none.expand_as(out), torch.zeros_like(out), out)


def ground_under(xy, z, size, resolution):
    """(N,) mean hit height of the rays under the base (``g`` of sensor_repr@1), misses filled as above."""
    import torch

    _, under = scan_regions(xy, size, resolution)
    finite = torch.isfinite(z)
    big = torch.finfo(z.dtype).max
    low = torch.where(finite, z, torch.full_like(z, big)).min(dim=1, keepdim=True).values
    low = torch.where(~finite.any(dim=1, keepdim=True), torch.zeros_like(low), low)
    return torch.where(finite, z, low.expand_as(z))[:, under].mean(dim=1)


def posture_signals(gravity_b, height):
    """(N, 3): fallen (0/1), tilt (deg from upright), height (m) from the body-frame gravity and base height."""
    import torch

    up = (-gravity_b[:, 2]).clamp(-1.0, 1.0)
    tilt = torch.rad2deg(torch.acos(up))
    fallen = (tilt > FALLEN_TILT_DEG).to(gravity_b.dtype)
    return torch.stack([fallen, tilt, height.to(gravity_b.dtype)], dim=1)


def command_share(cmd, scale):
    """(N,): the largest share of stick travel over the three velocity channels.

    ``scale`` = [[neg, pos]] per channel (lin_vel_x, lin_vel_y, ang_vel_z): 1 for a Push channel (its command
    is travel), the reference scale for a Cruise one. Capped at 1.
    """
    import torch

    c = cmd[:, :3]
    s = torch.as_tensor(scale, dtype=c.dtype, device=c.device)
    per = torch.where(c >= 0, c / s[:, 1].clamp_min(_EPS), -c / s[:, 0].clamp_min(_EPS))
    return per.max(dim=1).values.clamp(0.0, 1.0)


# ── the evaluator ──────────────────────────────────────────────────────────────────────────────────────


class BranchEvaluator:
    """Every IF's row in force, per env, vectorised over (envs x conditions).

    ``step(signals)`` takes the (N, len(GLOBAL_SIGNALS)) global signal matrix; the motion columns are its own
    state. ``cur`` / ``prev`` / ``alpha`` (N, nIF) are the row in force (``NO_ROW`` = no reference), the row
    it is fading out of and how far the fade has come (1 = done).
    """

    def __init__(self, table, num_envs, device, dt, telegraph_s=(10.0, 10.0), generator=None):
        import torch

        validate_table(table)
        self.table = table
        self.n = int(num_envs)
        self.device = device
        self.dt = float(dt)
        self.gen = generator
        self.if_ids = [f["id"] for f in table["ifs"]]
        n_if = len(self.if_ids)
        self.rmax = max(len(f["rows"]) for f in table["ifs"])
        n_glob = len(GLOBAL_SIGNALS)
        sim, tel = [], []
        row_of_cond, rows = [], []
        for i, f in enumerate(table["ifs"]):
            for k, r in enumerate(f["rows"]):
                rid = len(rows)
                rows.append((i, k, r))
                for c in (r.get("conds") or []):
                    kind = c["kind"]
                    neg = bool(c.get("not"))
                    if kind in KINDS_SIM:
                        if kind == "motion":
                            col = n_glob + 3 * i + MOTION_SIGNALS.index(c["signal"])
                        elif kind == "command":
                            col = GLOBAL_SIGNALS.index("command")
                        else:
                            col = GLOBAL_SIGNALS.index(c["signal"])
                        boolean = c.get("signal") in BOOLEAN_SIGNALS
                        op = c.get("op", "above")
                        v = float(c["v"]) if _num(c.get("v")) else 0.5
                        sim.append((rid, col, 1.0 if op == "above" else -1.0, v, float(c.get("for_s", 0.0)), neg))
                    else:
                        if kind in ("random", "api"):
                            lo = hi = float(c["every_s"])
                        else:
                            lo, hi = float(telegraph_s[0]), float(telegraph_s[1])
                        tel.append((rid, max(lo, self.dt), max(hi, lo, self.dt), neg,
                                    kind == "key" and c.get("latch", "press") == "press"))
        self.n_rows = len(rows)
        R, Cs, Ct = self.n_rows, len(sim), len(tel)
        f32 = torch.float32
        self.row_if = torch.tensor([i for i, _, _ in rows], dtype=torch.long, device=device)
        self.row_pos = torch.tensor([k for _, k, _ in rows], dtype=torch.long, device=device)
        self.row_else = torch.tensor([bool(r.get("else")) for _, _, r in rows], device=device)
        self.row_all = torch.tensor([r.get("when", "all") == "all" for _, _, r in rows], device=device)
        # (nIF, rmax) lookups: the flat row of each (IF, position), its switch and its blend.
        flat = torch.full((n_if, self.rmax), -1, dtype=torch.long, device=device)
        at_end = torch.zeros((n_if, self.rmax), dtype=torch.bool, device=device)
        blend = torch.zeros((n_if, self.rmax), dtype=f32, device=device)
        for rid, (i, k, r) in enumerate(rows):
            flat[i, k] = rid
            at_end[i, k] = r["switch"]["at"] == "clip_end"
            blend[i, k] = float(r["switch"]["blend_s"])
        self.flat, self.at_end, self.blend = flat, at_end, blend
        self.n_conds = torch.zeros((R,), dtype=f32, device=device)
        self.m_sim = torch.zeros((Cs, R), dtype=f32, device=device)
        self.m_tel = torch.zeros((Ct, R), dtype=f32, device=device)
        for j, (rid, *_rest) in enumerate(sim):
            self.m_sim[j, rid] = 1.0
            self.n_conds[rid] += 1.0
        for j, (rid, *_rest) in enumerate(tel):
            self.m_tel[j, rid] = 1.0
            self.n_conds[rid] += 1.0
        self.sim_col = torch.tensor([s[1] for s in sim], dtype=torch.long, device=device)
        self.sim_sign = torch.tensor([s[2] for s in sim], dtype=f32, device=device)
        self.sim_v = torch.tensor([s[3] for s in sim], dtype=f32, device=device)
        self.sim_for = torch.tensor([s[4] for s in sim], dtype=f32, device=device)
        self.sim_not = torch.tensor([s[5] for s in sim], dtype=torch.bool, device=device)
        self.tel_lo = torch.tensor([t[1] for t in tel], dtype=f32, device=device)
        self.tel_hi = torch.tensor([t[2] for t in tel], dtype=f32, device=device)
        self.tel_not = torch.tensor([t[3] for t in tel], dtype=torch.bool, device=device)
        self.tel_press = torch.tensor([t[4] for t in tel], dtype=torch.bool, device=device)
        # Clip length per (IF, position); NaN until the runner delivers it from the loaded clips.
        self.clip_s = torch.full((n_if, self.rmax), float("nan"), dtype=f32, device=device)
        self.needs_clip_s = bool(at_end.any()) or any(s[1] >= n_glob for s in sim)
        N = self.n
        self.timer = torch.zeros((N, Cs), dtype=f32, device=device)
        self.bits = torch.zeros((N, Ct), dtype=torch.bool, device=device)
        self.redraw = torch.zeros((N, Ct), dtype=f32, device=device)
        self.cur = torch.full((N, n_if), NO_ROW, dtype=torch.long, device=device)
        self.prev = torch.full((N, n_if), NO_ROW, dtype=torch.long, device=device)
        self.alpha = torch.ones((N, n_if), dtype=f32, device=device)
        self.dwell = torch.zeros((N, n_if), dtype=f32, device=device)
        self.layout = deploy_layout(table)
        self.reset(None)

    # -- state ------------------------------------------------------------------------------------------

    def _rand(self, shape):
        import torch

        return torch.rand(shape, device=self.device, generator=self.gen)

    def _period(self, shape):
        return self.tel_lo + (self.tel_hi - self.tel_lo) * self._rand(shape)

    def reset(self, env_ids):
        """A new episode: hold timers cleared, every telegraph bit re-drawn at a random phase, no row yet."""
        import torch

        ids = torch.arange(self.n, device=self.device) if env_ids is None else torch.as_tensor(
            env_ids, dtype=torch.long, device=self.device).reshape(-1)
        if ids.numel() == 0:
            return
        k = int(ids.numel())
        self.timer[ids] = 0.0
        if self.bits.shape[1]:
            self.bits[ids] = self._rand((k, self.bits.shape[1])) < 0.5
            self.redraw[ids] = self._period((k, self.bits.shape[1])) * self._rand((k, self.bits.shape[1]))
        self.cur[ids] = NO_ROW
        self.prev[ids] = NO_ROW
        self.alpha[ids] = 1.0
        self.dwell[ids] = 0.0

    def set_clip_durations(self, durations):
        """``{(if id, row position): seconds}``: the length of the clip each row passes (from the loaded clips)."""
        for (fid, k), sec in durations.items():
            if fid in self.if_ids and 0 <= int(k) < self.rmax and _num(sec) and sec > 0:
                self.clip_s[self.if_ids.index(fid), int(k)] = float(sec)

    def _clip_len(self, rows):
        """(N, nIF) length of the clip at row positions ``rows`` (NO_ROW reads infinite)."""
        import torch

        idx = rows.clamp_min(0)
        n_if = len(self.if_ids)
        length = self.clip_s[torch.arange(n_if, device=self.device).unsqueeze(0).expand_as(idx), idx]
        return torch.where(rows >= 0, length, torch.full_like(length, float("inf")))

    def motion_signals(self):
        """(N, 3 * nIF): per IF, ended (0/1), time (s) and progress (0-1) of the clip the slot plays."""
        import torch

        length = self._clip_len(self.cur)
        has = self.cur >= 0
        prog = torch.where(has, (self.dwell / length.clamp_min(_EPS)).clamp(0.0, 1.0), torch.zeros_like(self.dwell))
        ended = (has & (self.dwell + _EPS >= length)).to(self.dwell.dtype)
        return torch.stack([ended, self.dwell, prog], dim=2).reshape(self.n, -1)

    # -- one step ---------------------------------------------------------------------------------------

    def step(self, global_signals):
        """Advance one control step; returns ``cur`` (N, nIF)."""
        import torch

        if self.needs_clip_s and bool(torch.isnan(self.clip_s[self.flat >= 0]).any()):
            raise RuntimeError("[UnitPort][motion signals] an IF switches at the clip's end or reads its motion, "
                               "and the clip lengths were never delivered to the motion_signals term")
        dt = self.dt
        self.dwell += dt
        fading = self.alpha < 1.0
        if bool(fading.any()):
            b = self._gather(self.blend, self.cur)
            step = torch.where(b > _EPS, dt / b.clamp_min(_EPS), torch.ones_like(b))
            self.alpha = torch.where(fading, (self.alpha + step).clamp(max=1.0), self.alpha)
        S = torch.cat([global_signals.to(torch.float32), self.motion_signals()], dim=1)
        true_count = torch.zeros((self.n, self.n_rows), dtype=torch.float32, device=self.device)
        if self.sim_col.numel():
            raw = (self.sim_sign * (S[:, self.sim_col] - self.sim_v)) > 0
            self.timer = torch.where(raw, self.timer + dt, torch.zeros_like(self.timer))
            held = raw & (self.timer + _EPS >= self.sim_for)
            held = held ^ self.sim_not
            true_count += held.to(torch.float32) @ self.m_sim
        if self.bits.shape[1]:
            self.redraw -= dt
            due = self.redraw <= 0
            if bool(due.any()):
                draw = self._rand(self.bits.shape) < 0.5
                flipped = torch.where(self.tel_press, self.bits ^ draw, draw)
                self.bits = torch.where(due, flipped, self.bits)
                self.redraw = torch.where(due, self.redraw + self._period(self.bits.shape), self.redraw)
            true_count += (self.bits ^ self.tel_not).to(torch.float32) @ self.m_tel
        n = self.n_conds.unsqueeze(0)
        row_ok = torch.where(self.row_all, (true_count >= n - 0.5) & (n > 0), true_count > 0.5) | self.row_else
        # First passing row per IF (top first); none passing = NO_ROW.
        pad = torch.zeros((self.n, len(self.if_ids), self.rmax), dtype=torch.bool, device=self.device)
        valid = self.flat >= 0
        pad[:, valid] = row_ok[:, self.flat[valid]]
        pos = torch.arange(self.rmax, device=self.device).expand_as(pad)
        first = torch.where(pad, pos, torch.full_like(pos, self.rmax)).min(dim=2).values
        cand = torch.where(first < self.rmax, first, torch.full_like(first, NO_ROW))
        change = cand != self.cur
        need_end = change & (cand >= 0) & (self.cur >= 0) & self._gather(self.at_end, cand)
        ended = self.dwell + _EPS >= self._clip_len(self.cur)
        do = change & (~need_end | ended)
        if bool(do.any()):
            fade = (self.cur >= 0) & (cand >= 0) & (self._gather(self.blend, cand) > _EPS)
            self.prev = torch.where(do, self.cur, self.prev)
            self.alpha = torch.where(do, torch.where(fade, torch.zeros_like(self.alpha), torch.ones_like(self.alpha)),
                                     self.alpha)
            self.cur = torch.where(do, cand, self.cur)
            self.dwell = torch.where(do, torch.zeros_like(self.dwell), self.dwell)
        return self.cur

    def _gather(self, table, rows):
        """(N, nIF) value of the (nIF, rmax) ``table`` at row positions ``rows`` (NO_ROW reads position 0)."""
        import torch

        idx = rows.clamp_min(0)
        n_if = len(self.if_ids)
        return table[torch.arange(n_if, device=self.device).unsqueeze(0).expand_as(idx), idx]

    def deploy_onehot(self):
        """(N, deploy_dim): one-hot of the row in force of each IF holding a deploy-only condition."""
        import torch

        parts = []
        for fid, rows in self.layout:
            i = self.if_ids.index(fid)
            cur = self.cur[:, i]
            hot = torch.zeros((self.n, rows), dtype=torch.float32, device=self.device)
            has = cur >= 0
            if bool(has.any()):
                hot[has, cur[has]] = 1.0
            parts.append(hot)
        if not parts:
            return torch.zeros((self.n, 0), dtype=torch.float32, device=self.device)
        return torch.cat(parts, dim=1)


# ── the Isaac Lab command term ─────────────────────────────────────────────────────────────────────────


class MotionSignalsTermMixin:
    """The ``motion_signals`` command term's behaviour; the generated env cfg mixes it into Isaac Lab's
    ``CommandTerm`` (whose import exists only inside the simulator) and calls :meth:`_msig_init`.

    cfg fields: ``table`` (the branch table), ``cmd_scale`` ([[neg, pos]] per velocity channel),
    ``telegraph_s`` (the command resample clock, s), ``scan_size`` / ``scan_resolution`` (the grid of the
    height scanner, None without one), ``velocity_command`` (the velocity term's name).
    """

    def _msig_init(self, cfg, env):
        import torch

        self._msig_env = env
        self._msig_cfg = cfg
        self._msig = BranchEvaluator(cfg.table, env.num_envs, env.device, float(env.step_dt),
                                     telegraph_s=tuple(cfg.telegraph_s or (10.0, 10.0)))
        self._msig_xy = None
        self._msig_hot = torch.zeros((env.num_envs, max(1, deploy_dim(cfg.table))), device=env.device)

    @property
    def command(self):
        """(N, nIF): the row in force of every IF, NO_ROW = none (read by the router and logged)."""
        return self._msig.cur.to(torch_float())

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids):
        self._msig.reset(env_ids)

    def _update_command(self):
        self._msig.step(self._msig_signals())

    def branch_state(self):
        """(if ids, cur, prev, alpha), each tensor (N, nIF)."""
        e = self._msig
        return e.if_ids, e.cur, e.prev, e.alpha

    def branch_onehot(self):
        return self._msig.deploy_onehot()

    def set_clip_durations(self, durations):
        self._msig.set_clip_durations(durations)

    def _msig_signals(self):
        import torch

        from application.training.isaac_lab import il_compat as _ilc

        env, cfg = self._msig_env, self._msig_cfg
        n = env.num_envs
        out = torch.zeros((n, len(GLOBAL_SIGNALS)), device=env.device)
        robot = env.scene["robot"]
        ground = None
        if cfg.scan_size is not None:
            scanner = env.scene.sensors["height_scanner"]
            if self._msig_xy is None:
                starts = _ilc.t(scanner.ray_starts)
                self._msig_xy = (starts[0, :, :2] if starts.dim() == 3 else starts[:, :2]).to(torch.float32)
            z = _ilc.t(scanner.data.ray_hits_w)[..., 2].to(torch.float32)
            out[:, 0:3] = height_scan_signals(self._msig_xy, z, cfg.scan_size, cfg.scan_resolution)
            ground = ground_under(self._msig_xy, z, cfg.scan_size, cfg.scan_resolution)
        if ground is None:
            ground = _ilc.t(env.scene.env_origins)[:, 2]
        base_z = _ilc.t(robot.data.root_pos_w)[:, 2]
        out[:, 3:6] = posture_signals(_ilc.t(robot.data.projected_gravity_b).to(torch.float32), base_z - ground)
        cmd = env.command_manager.get_term(cfg.velocity_command).command
        out[:, 6] = command_share(_ilc.t(cmd).to(torch.float32), cfg.cmd_scale)
        return out


def torch_float():
    import torch

    return torch.float32


def branch_clip_durations(task_items, clips):
    """``{(if id, row position): seconds}`` from the AMP task items of type ``branch`` and the loaded clips:
    the longest clip a branch's source file resolved to."""
    from application.training.amp.tag_router import partition_clips_by_task_item

    branches = [t for t in task_items if (getattr(t, "activation", None) or {}).get("type") == "branch"]
    if not branches:
        return {}
    groups = partition_clips_by_task_item(clips, branches)
    out = {}
    for t in branches:
        act = t.activation
        got = [float(getattr(c, "duration_s", 0.0) or 0.0) for c in groups.get(str(t.id), [])]
        if got:
            key = (str(act["if"]), int(act["row"]))
            out[key] = max(out.get(key, 0.0), max(got))
    return out
