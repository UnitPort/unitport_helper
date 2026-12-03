"""rsl_rl PPO with grouped advantages (training_pipeline_design.md §4.4 item 3) and learning-rate groups
(training_method_panel_design.md §6.2).

The launcher names this class (``CLASS_NAME``) only when ``advantage_norm == "grouped"`` or a critic rate / rate bound
is set; otherwise it keeps rsl_rl's own ``PPO``, so those runs build exactly what they built before.
Imports rsl_rl at module import: the Kit interpreter has it, the compile service never imports this module.
"""
from __future__ import annotations

from rsl_rl.algorithms import PPO

from application.training import advantage_norm as AN
from application.training import lr_groups as LG

CLASS_NAME = "application.training.rsl_grouped_ppo:UnitportPPO"


class UnitportPPO(PPO):
    """``PPO`` with per-Task-category advantages (``grouped``) and/or a fixed critic rate and adaptive-rate bounds."""

    def __init__(self, *args, advantage_norm: str = AN.GLOBAL, advantage_group: dict | None = None,
                 critic_learning_rate: float | None = None, lr_min: float | None = None, lr_max: float | None = None,
                 **kwargs):
        super().__init__(*args, **kwargs)
        self.critic_learning_rate, self.lr_min, self.lr_max = LG.check(critic_learning_rate, lr_min, lr_max)
        if LG.active(self.critic_learning_rate, self.lr_min, self.lr_max):
            group = self.optimizer.param_groups[0]
            groups = (LG.split_actor_critic(group, self.critic.parameters(), self.critic_learning_rate)
                      if self.critic_learning_rate is not None else [dict(group)])
            # Actor (with the std parameters) stays group 0: rsl_rl's load() reads the rate back from group 0.
            LG.install(self, original=[list(group["params"])], groups=groups, actor=0,
                       critic=1 if self.critic_learning_rate is not None else None,
                       critic_learning_rate=self.critic_learning_rate, lr_min=self.lr_min, lr_max=self.lr_max)
        self.advantage_norm = AN.check_mode(advantage_norm)
        if self.advantage_norm == AN.GROUPED:
            if self.normalize_advantage_per_mini_batch:
                raise ValueError("advantage_norm grouped normalizes the whole rollout; "
                                 "normalize_advantage_per_mini_batch must be off")
            if not isinstance(advantage_group, dict) or not {"obs_group", "start", "stop"} <= set(advantage_group):
                raise ValueError("advantage_norm grouped needs advantage_group {obs_group, start, stop}")
        self.advantage_group = dict(advantage_group) if advantage_group else None

    def compute_returns(self, obs) -> None:
        super().compute_returns(obs)
        if self.advantage_norm != AN.GROUPED:
            return
        st = self.storage
        g = self.advantage_group
        ids = AN.group_ids(st.observations[g["obs_group"]], int(g["start"]), int(g["stop"]))
        # The parent normalized globally in place; returns - values is the raw advantage it started from.
        st.advantages = AN.normalize(st.returns - st.values, ids, AN.GROUPED)
