"""Keep a world whose physics went non-finite out of training, and say so.

One world's state can turn non-finite while the other 4095 stay sound (navigation_design.md
§5.1.1 row a', scene_editor_design.md Part 8 P5). Left alone, its NaN observation reaches the
policy, the NaN action and reward reach the PPO batch, and one update poisons every weight. The
guard runs inside ``env.step`` on both engines:

* after physics, before the termination terms are read, it checks every scene asset's root pose,
  root velocity and joint state per env; a non-finite env is ended as a time-out, so the env
  resets it this very step (on Newton that reset also zeros the solver's per-world warm start,
  ``SolverMuJoCo.reset``) and PPO bootstraps the transition from the value of the last sound
  observation instead of treating it as a failure;
* the reward manager's result for that env is zeroed and its episode sums are restored, so the
  poisoned step contributes nothing to the batch or to the logged episode reward;
* an observation row that is still non-finite after the reset is replaced by zeros and counted
  separately, so the policy never sees it.

Every occurrence is counted and reported as a ``[UnitPort][NONFINITE] WARNING:`` line, at most once
per ``report_every`` env steps while new ones arrive, and once more when training ends. The contacts
``newton_compat`` drops (points outside their own shape) are reported the same way under
``[UnitPort][CONTACT]``.
"""
from __future__ import annotations

_FIELDS = ("root_pose_w", "root_link_pose_w", "root_vel_w", "root_com_vel_w", "joint_pos", "joint_vel",
           "object_pose_w", "object_link_pose_w", "object_vel_w", "object_com_vel_w")


def _torch_view(x):
    view = getattr(x, "torch", None)
    if view is not None:
        return view
    if x is not None and type(x).__module__.startswith("warp"):
        import warp as wp
        return wp.to_torch(x)
    return x


class NonFiniteGuard:
    def __init__(self, env, report_every: int = 24):
        import torch

        self._torch = torch
        u = getattr(env, "unwrapped", env)
        self.env = u
        self.report_every = max(1, int(report_every))
        scene = u.scene
        assets = []
        for group in ("articulations", "rigid_objects", "rigid_object_collections"):
            assets += list((getattr(scene, group, None) or {}).items())
        self.assets = assets
        self.bad = torch.zeros(u.num_envs, dtype=torch.bool, device=u.device)
        self.steps = 0
        self.env_steps_hit = 0
        self.events = 0
        self.obs_rows = 0
        self.last_worlds: list = []
        self.reported = (0, 0)
        self.last_report_step = -self.report_every
        self.contacts_reported = 0
        tm, rm = u.termination_manager, u.reward_manager
        self._t_compute, self._r_compute = tm.compute, rm.compute
        tm.compute = self._terminations
        rm.compute = self._rewards
        om = getattr(u, "observation_manager", None)
        self._o_compute = getattr(om, "compute", None)
        if self._o_compute is not None:
            om.compute = self._observations

    # -- per-step hooks -------------------------------------------------------

    def mask(self):
        """(num_envs,) bool: some state of some scene asset in that env is not finite."""
        torch = self._torch
        bad = torch.zeros_like(self.bad)
        n = bad.shape[0]
        for _name, asset in self.assets:
            data = getattr(asset, "data", None)
            for field in _FIELDS:
                try:
                    x = _torch_view(getattr(data, field, None))
                except Exception:  # noqa: BLE001 - a field this asset kind or version does not carry
                    continue
                if not isinstance(x, torch.Tensor) or x.ndim == 0 or x.shape[0] != n or not x.is_floating_point():
                    continue
                bad |= ~torch.isfinite(x.reshape(n, -1)).all(dim=1)
        return bad

    def _terminations(self, *args, **kwargs):
        out = self._t_compute(*args, **kwargs)
        self.steps += 1
        bad = self.mask().to(out.device)
        self.bad = bad
        if bool(bad.any()):
            tm = self.env.termination_manager
            tm._truncated_buf |= bad
            out = out | bad
            ids = bad.nonzero().flatten().tolist()
            self.events += 1
            self.env_steps_hit += len(ids)
            self.last_worlds = ids[:8]
        self.report()
        return out

    def _rewards(self, *args, **kwargs):
        bad = self.bad
        if not bool(bad.any()):
            return self._r_compute(*args, **kwargs)
        rm = self.env.reward_manager
        sums = getattr(rm, "_episode_sum_buf", None)
        if sums is not None:
            keep = sums[bad].clone()
        else:
            keep = {k: v[bad].clone() for k, v in rm._episode_sums.items()}
        out = self._r_compute(*args, **kwargs)
        if sums is not None:
            sums[bad] = keep
        else:
            for k, v in keep.items():
                rm._episode_sums[k][bad] = v
        step = getattr(rm, "_step_reward", None)
        if step is not None:
            step[bad] = 0.0
        out[bad] = 0.0
        return out

    def _observations(self, *args, **kwargs):
        obs = self._o_compute(*args, **kwargs)
        self._scrub(obs)
        return obs

    def _scrub(self, obs):
        torch = self._torch
        if isinstance(obs, torch.Tensor):
            if obs.is_floating_point() and obs.ndim >= 1:
                rows = ~torch.isfinite(obs.reshape(obs.shape[0], -1)).all(dim=1)
                if bool(rows.any()):
                    self.obs_rows += int(rows.sum())
                    obs[rows] = 0.0
            return
        if isinstance(obs, dict) or hasattr(obs, "items"):
            for v in obs.values():
                self._scrub(v)

    # -- reporting -------------------------------------------------------------

    def report(self, final: bool = False) -> bool:
        """Print one WARNING line when there is something new to say; returns whether it printed."""
        if final or self.steps % self.report_every == 0:
            self._report_contacts(final)
        now = (self.env_steps_hit, self.obs_rows)
        if now == self.reported or (not final and self.steps - self.last_report_step < self.report_every):
            return False
        self.reported = now
        self.last_report_step = self.steps
        print(f"[UnitPort][NONFINITE] WARNING: physics went non-finite in {self.env_steps_hit} env-step(s) over "
              f"{self.events} step(s) of {self.steps}{' (training ended)' if final else ''}; latest envs "
              f"{self.last_worlds}. Each was reset at once and its step was left out of the reward; "
              f"observation rows replaced by zeros: {self.obs_rows}.", flush=True)
        return True


    def _report_contacts(self, final: bool) -> None:
        try:
            from application.training.isaac_lab.newton_compat import rejected_detail
            total, first, nonfinite, off, far = rejected_detail()
        except Exception:  # noqa: BLE001 - not the Newton engine, or the correction is not installed
            return
        if total <= self.contacts_reported:
            return
        self.contacts_reported = total
        pair = (" first between %s and %s;" % first[0]) if first else ""
        print(f"[UnitPort][CONTACT] WARNING: the collision detector produced {total} impossible contact(s) so far"
              f"{' (training ended)' if final else ''}, dropped before the solver:{pair} {off} with a point up to "
              f"{far:.2f} m outside its own shape, {nonfinite} non-finite.", flush=True)


_GUARD = None


def install(env, report_every: int = 24):
    """Install the guard on an env (once); returns it."""
    global _GUARD
    _GUARD = NonFiniteGuard(env, report_every=report_every)
    return _GUARD


def finish() -> None:
    """The closing line, if anything was ever caught."""
    if _GUARD is not None:
        _GUARD.report(final=True)
