"""Owner-routed DAgger for a Training Pipeline distillation run (training_pipeline_design.md §5.4, step C4).

The student acts on its own state distribution. Each env's label is the action of the teacher that owns the env's
Task category (the ``task_mode`` one-hot of the student's observation group), evaluated on that teacher's own
``teacher_<key>`` observation group with the teacher's own (frozen) observation normalizer. The loss is MSE or Huber
over the owned envs; a recurrent student is trained by truncated BPTT over ``gradient_length`` steps.

Not a subclass of rsl_rl ``Distillation`` (one teacher, rsl_rl teacher format, version unmeasured on the pod): this
class is an rsl_rl *algorithm* that the stock ``OnPolicyRunner`` builds through ``construct_algorithm``. The student
is the PPO path's actor model (rsl_rl ``MLPModel`` / ``RNNModel`` from the same cfg), saved as
``student_state_dict``, so ``policy_checkpoint.load_actor`` and ``onnx_export`` read it like any rsl_rl actor.
Teachers are read by the same ``load_actor`` (rsl_rl modular, AMP ActorCritic, an earlier student).

Imports torch / rsl_rl at module import: only the Kit interpreter (and CPU tests) import it; the compile service and
the bundle finalizer use ``distill_plan``.
"""
from __future__ import annotations

import torch
from torch import nn

from application.training import advantage_norm as AN
from application.training import distill_plan as DP

#: ``group_ids`` returns this for an env whose one-hot has no column set (no category drawn yet): no label, no loss.
UNOWNED = -1


class FrozenTeacher(nn.Module):
    """One expert: its actor as ``load_actor`` rebuilt it, its observation normalizer as constants, and (for a
    recurrent expert) its hidden state per env. ``forward`` maps the flat ``teacher_<key>`` observation to the
    deterministic action."""

    def __init__(self, key, obs_group, actor, normalizer, layout):
        super().__init__()
        self.key = key
        self.obs_group = obs_group
        self.actor = actor
        self.layout = dict(layout)
        self.recurrent = layout.get("recurrent")
        if normalizer is not None:
            self.register_buffer("obs_mean", normalizer["mean"].clone())
            self.register_buffer("obs_den", normalizer["den"].clone())
        else:
            self.obs_mean = self.obs_den = None
        self.hidden = None
        for param in self.parameters():
            param.requires_grad_(False)
        self.eval()

    @classmethod
    def load(cls, teacher, device):
        from application.training.policy_checkpoint import load_actor
        actor, normalizer, layout = load_actor(teacher["path"], activation=teacher["activation"])
        if layout.get("image_inputs"):
            raise DP.DistillPlanError(f"teacher {teacher['key']!r}: an image-encoder policy cannot label here")
        if teacher.get("obs_dim") is not None and int(teacher["obs_dim"]) != int(layout["obs_dim"]):
            raise DP.DistillPlanError(f"teacher {teacher['key']!r}: the checkpoint reads {layout['obs_dim']} values, "
                                      f"the compiled group {teacher['obs_group']!r} is {teacher['obs_dim']} wide")
        return cls(teacher["key"], teacher["obs_group"], actor, normalizer, layout).to(device)

    def train(self, mode=True):  # noqa: D102 - a teacher never leaves eval mode
        return super().train(False)

    @torch.no_grad()
    def forward(self, obs):
        x = obs if self.obs_mean is None else (obs - self.obs_mean) / self.obs_den
        if self.recurrent is None:
            return self.actor(x)
        if self.hidden is None or self._width(self.hidden) != x.shape[0]:
            shape = (int(self.recurrent["num_layers"]), x.shape[0], int(self.recurrent["hidden_size"]))
            zeros = torch.zeros(shape, device=x.device, dtype=x.dtype)
            self.hidden = (zeros, zeros.clone()) if self.recurrent["rnn_type"] == "lstm" else zeros
        if isinstance(self.hidden, tuple):
            action, h, c = self.actor(x, *self.hidden)
            self.hidden = (h, c)
        else:
            action, self.hidden = self.actor(x, self.hidden)
        return action

    @staticmethod
    def _width(hidden):
        return (hidden[0] if isinstance(hidden, tuple) else hidden).shape[1]

    @torch.no_grad()
    def reset(self, dones):
        if self.hidden is None or dones is None:
            return
        done = dones.reshape(-1).bool()
        for h in (self.hidden if isinstance(self.hidden, tuple) else (self.hidden,)):
            h[:, done, :] = 0.0


def owner_ids(obs, route, table, num_envs, device):
    """Teacher index per env (``UNOWNED`` where no category is set): the ``task_mode`` columns of the route's group,
    mapped through ``owner_table``. With no route every env belongs to the only teacher."""
    if route is None:
        return torch.zeros(num_envs, dtype=torch.long, device=device)
    column = AN.group_ids(obs[route["obs_group"]], int(route["start"]), int(route["stop"]))
    lookup = torch.as_tensor(table, dtype=torch.long, device=column.device)
    return torch.where(column >= 0, lookup[column.clamp(min=0)], torch.full_like(column, UNOWNED))


def route_labels(teacher_actions, owners):
    """``[N, A]`` labels: row ``i`` is teacher ``owners[i]``'s action (zeros where unowned) from ``[T, N, A]``."""
    index = owners.clamp(min=0).view(1, -1, 1).expand(1, owners.shape[0], teacher_actions.shape[-1])
    labels = teacher_actions.gather(0, index).squeeze(0)
    return torch.where((owners >= 0).view(-1, 1), labels, torch.zeros_like(labels))


def _hidden_detached(hidden):
    if hidden is None:
        return None
    if isinstance(hidden, tuple):
        return tuple(h.clone().detach() for h in hidden)
    return hidden.clone().detach()


def _hidden_rows(hidden, rows):
    if hidden is None:
        return None
    if isinstance(hidden, tuple):
        return tuple(h[:, rows, :].contiguous() for h in hidden)
    return hidden[:, rows, :].contiguous()


def _hidden_keep(hidden, keep):
    """Zero the hidden state of done envs WITHOUT writing in place into a tensor the graph still needs."""
    if hidden is None:
        return None
    mask = keep.view(1, -1, 1).to(dtype=(hidden[0] if isinstance(hidden, tuple) else hidden).dtype)
    if isinstance(hidden, tuple):
        return tuple(h * mask for h in hidden)
    return hidden * mask


class UnitportRoutedDistillation:
    """rsl_rl algorithm: DAgger with one label source per Task category (see the module docstring)."""

    unitport_distillation = True

    def __init__(self, student, teachers, storage, *, route=None, table=None, student_groups=("policy",),
                 loss_type="mse", learning_rate=1e-3, num_learning_epochs=1, gradient_length=15, num_mini_batches=1,
                 max_grad_norm=None, device="cpu", multi_gpu_cfg=None, **_unused):
        if multi_gpu_cfg is not None:
            raise ValueError("a distillation run trains on one GPU")
        if loss_type not in DP.LOSSES:
            raise ValueError(f"distillation loss must be one of {list(DP.LOSSES)}, got {loss_type!r}")
        self.device = device
        self.student = student.to(device)
        self.actor = self.student
        self.teachers = nn.ModuleList(teachers).to(device)
        self.storage = storage
        self.route = route
        self.table = list(table) if table is not None else None
        if route is None and len(self.teachers) != 1:
            raise ValueError("several teachers need a task_mode route")
        self.student_groups = list(student_groups)
        self.loss_type = loss_type
        self.loss_fn = {"mse": nn.functional.mse_loss, "huber": nn.functional.huber_loss}[loss_type]
        self.learning_rate = float(learning_rate)
        self.num_learning_epochs = int(num_learning_epochs)
        self.gradient_length = int(gradient_length)
        self.num_mini_batches = int(num_mini_batches)
        self.max_grad_norm = max_grad_norm
        self.optimizer = torch.optim.Adam(self.student.parameters(), lr=self.learning_rate)
        self.transition = type(storage).Transition()
        steps, envs = storage.num_transitions_per_env, storage.num_envs
        self.owners = torch.full((steps, envs), UNOWNED, dtype=torch.long, device=device)
        self.rollout_hidden = None
        self.rnd = None
        self.num_updates = 0

    # ── rollout ──────────────────────────────────────────────────────────────────────────────────────────────────

    def label(self, obs):
        """(labels ``[N, A]``, owner teacher per env) for the current observations."""
        num_envs = obs.batch_size[0]
        owners = owner_ids(obs, self.route, self.table, num_envs, self.device)
        actions = torch.stack([teacher(obs[teacher.obs_group]) for teacher in self.teachers])
        return route_labels(actions, owners), owners

    def act(self, obs):
        if self.storage.step == 0:
            self.rollout_hidden = _hidden_detached(self.student.get_hidden_state())
        # The student's own mean: the states it visits are the states it is taught on (DAgger).
        actions = self.student(obs).detach()
        if getattr(self.student, "distribution", None) is not None:
            self.student.distribution.update(actions)
        labels, owners = self.label(obs)
        self.owners[self.storage.step].copy_(owners)
        self.transition.actions = actions
        self.transition.privileged_actions = labels
        self.transition.observations = obs.select(*self.student_groups)
        return actions

    def process_env_step(self, obs, rewards, dones, extras):
        self.student.update_normalization(obs)
        self.transition.rewards = rewards
        self.transition.dones = dones
        self.storage.add_transition(self.transition)
        self.transition.clear()
        self.student.reset(dones)
        for teacher in self.teachers:
            teacher.reset(dones)

    def compute_returns(self, obs):
        """No returns: the labels are the targets."""

    # ── update ───────────────────────────────────────────────────────────────────────────────────────────────────

    def _step(self, loss):
        self.optimizer.zero_grad()
        loss.backward()
        if self.max_grad_norm:
            nn.utils.clip_grad_norm_(self.student.parameters(), self.max_grad_norm)
        self.optimizer.step()

    def update(self):
        self.num_updates += 1
        st = self.storage
        live = _hidden_detached(self.student.get_hidden_state())
        start = _hidden_detached(self.rollout_hidden)
        rows_all = torch.arange(st.num_envs, device=self.device)
        chunks = [rows for rows in rows_all.chunk(self.num_mini_batches) if rows.numel()]
        totals = torch.zeros(len(self.teachers), device=self.device)
        counts = torch.zeros(len(self.teachers), device=self.device)
        mean_loss, terms = 0.0, 0
        for _epoch in range(self.num_learning_epochs):
            for rows in chunks:
                self.student.reset(hidden_state=_hidden_rows(start, rows))
                pending, steps = None, 0
                for t in range(st.num_transitions_per_env):
                    owned = self.owners[t, rows] >= 0
                    actions = self.student(st.observations[t][rows])
                    if bool(owned.any()):
                        loss = self.loss_fn(actions[owned], st.privileged_actions[t][rows][owned])
                        pending = loss if pending is None else pending + loss
                        mean_loss += float(loss.detach())
                        terms += 1
                        with torch.no_grad():
                            err = self.loss_fn(actions[owned], st.privileged_actions[t][rows][owned],
                                               reduction="none").mean(dim=-1)
                            ids = self.owners[t, rows][owned]
                            totals.index_add_(0, ids, err)
                            counts.index_add_(0, ids, torch.ones_like(err))
                    steps += 1
                    if steps % self.gradient_length == 0 and pending is not None:
                        self._step(pending)
                        pending = None
                        self.student.reset(hidden_state=_hidden_detached(self.student.get_hidden_state()))
                    done = st.dones[t][rows].view(-1)
                    if bool(done.any()):
                        self.student.reset(hidden_state=_hidden_keep(self.student.get_hidden_state(), done == 0))
                if pending is not None:
                    self._step(pending)
        st.clear()
        self.student.reset(hidden_state=live)
        out = {"behavior": mean_loss / max(terms, 1)}
        for index, teacher in enumerate(self.teachers):
            if counts[index] > 0:
                out[f"behavior_{teacher.key}"] = float(totals[index] / counts[index])
        return out

    # ── runner protocol ──────────────────────────────────────────────────────────────────────────────────────────

    def train_mode(self):
        self.student.train()
        self.teachers.eval()

    def eval_mode(self):
        self.student.eval()
        self.teachers.eval()

    def get_policy(self):
        return self.student

    def save(self):
        return {"student_state_dict": self.student.state_dict(), "optimizer_state_dict": self.optimizer.state_dict(),
                "unitport_distill": {"schema": DP.RUN_SCHEMA, "loss": self.loss_type, "route": self.route,
                                     "teachers": [t.key for t in self.teachers]}}

    def load(self, loaded_dict, load_cfg=None, strict=True):
        """A distillation save resumes student + optimizer (+ iteration); an rsl_rl PPO save (``actor_state_dict``)
        or ``load_cfg={"actor": True}`` warm-starts the student weights only."""
        if "student_state_dict" in loaded_dict:
            state = loaded_dict["student_state_dict"]
        elif "actor_state_dict" in loaded_dict:
            state = loaded_dict["actor_state_dict"]
            load_cfg = {"actor": True}
        else:
            raise ValueError("a distillation run loads a student (student_state_dict) or an rsl_rl actor "
                             "(actor_state_dict)")
        self.student.load_state_dict(state, strict=strict)
        warm = isinstance(load_cfg, dict) and load_cfg.get("actor") and not load_cfg.get("optimizer")
        if not warm and "optimizer_state_dict" in loaded_dict:
            self.optimizer.load_state_dict(loaded_dict["optimizer_state_dict"])
        return not warm and (load_cfg is None or bool(load_cfg.get("iteration")))

    def broadcast_parameters(self):
        raise RuntimeError("a distillation run trains on one GPU")

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        """Build student, teachers and storage from the runner cfg ``distill_plan.agent_dict`` wrote."""
        from rsl_rl.storage import RolloutStorage
        from rsl_rl.utils import resolve_callable

        alg_cfg = dict(cfg["algorithm"])
        alg_cfg.pop("class_name", None)
        if alg_cfg.get("rnd_cfg") is not None or alg_cfg.get("symmetry_cfg") is not None:
            raise ValueError("RND and symmetry are not part of a distillation run")
        cfg["algorithm"]["rnd_cfg"] = None
        cfg["algorithm"]["symmetry_cfg"] = None
        student_cfg = dict(cfg["student"])
        if isinstance(student_cfg.get("distribution_cfg"), dict):
            student_cfg["distribution_cfg"] = dict(student_cfg["distribution_cfg"])
        student_class = resolve_callable(student_cfg.pop("class_name"))
        groups = cfg["obs_groups"]["student"]
        missing = [g for g in groups if g not in obs.keys()]
        if missing:
            raise ValueError(f"the environment has no student observation group {missing}")
        student = student_class(obs, cfg["obs_groups"], "student", env.num_actions, **student_cfg).to(device)
        print(f"Student Model: {student}")
        teachers = []
        for row in alg_cfg.pop("teachers"):
            if row["obs_group"] not in obs.keys():
                raise ValueError(f"teacher {row['key']!r}: the environment has no group {row['obs_group']!r}")
            teacher = FrozenTeacher.load(row, device)
            width = int(obs[row["obs_group"]].shape[-1])
            if width != int(teacher.layout["obs_dim"]):
                raise ValueError(f"teacher {row['key']!r}: group {row['obs_group']!r} is {width} wide, the teacher "
                                 f"reads {teacher.layout['obs_dim']}")
            if int(teacher.layout["action_dim"]) != int(env.num_actions):
                raise ValueError(f"teacher {row['key']!r} outputs {teacher.layout['action_dim']} actions, this "
                                 f"environment takes {env.num_actions}")
            teachers.append(teacher)
            print(f"Teacher {row['key']} ({row['obs_group']}, {teacher.layout['format']}): {row['task_modes']}")
        route = alg_cfg.pop("route")
        table = None
        if route is not None:
            table = DP.owner_table(route["modes"], [{"key": t.key, "task_modes": row["task_modes"]}
                                                    for t, row in zip(teachers, cfg["algorithm"]["teachers"])])
        storage = RolloutStorage("distillation", env.num_envs, cfg["num_steps_per_env"], obs.select(*groups),
                                 [env.num_actions], device)
        return UnitportRoutedDistillation(student, teachers, storage, route=route, table=table,
                                          student_groups=groups, device=device,
                                          multi_gpu_cfg=cfg.get("multi_gpu"), **alg_cfg)
