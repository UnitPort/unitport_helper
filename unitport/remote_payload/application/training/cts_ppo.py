"""rsl_rl PPO trained as a concurrent teacher and student (``paradigm: cts``, sensors_design.md LDR-8 c).

Contract: knowledges/sensors_design.md §22 continuation 11; the plan is ``cts_plan``, the networks ``cts_net``.
The launcher names ``CLASS_NAME`` only for a compiled ``unitport_cts`` plan. Imports rsl_rl at module import: the
Kit interpreter has it, the compile service never imports this module.

One run, one action head. Each rollout the first ``n_student`` environments act through the STUDENT encoder (the
policy observation: the sensor representation and the proprioceptive history) and the rest through the TEACHER
encoder (the critic observation: exact LiDAR views and the critic-only terms). The head sees the latent and the
current proprioception. PPO trains the teacher encoder, the head and the critic on every row; a student row's
surrogate is weighted by the warm-up ramp and never reaches the student encoder (its latent is detached). The
student encoder learns only from the latent loss: mean squared distance to the teacher's latent (stop-gradient),
with its own optimizer. Only the student and the head are exported.
"""
from __future__ import annotations

import copy

import torch
from torch import nn
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.modules.normalization import EmpiricalNormalization
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import resolve_callable, resolve_obs_groups

from application.training import cts_net as N
from application.training import cts_plan as P
from application.training.rsl_grouped_ppo import UnitportPPO

CLASS_NAME = P.CLASS_NAME


def _split_groups(obs: TensorDict, groups):
    flat, images = [], []
    for g in groups:
        shape = tuple(obs[g].shape)
        if len(shape) == 2:
            flat.append(g)
        elif len(shape) == 4:
            images.append(g)
        else:
            raise ValueError(f"teacher-student training reads flat or image observations; {g!r} is {shape}")
    return flat, images


class CTSActor(nn.Module):
    """The actor: teacher encoder, student encoder, one shared head and its Gaussian; duck-types rsl_rl MLPModel."""

    is_recurrent = False

    def __init__(self, obs: TensorDict, obs_groups: dict, output_dim: int, *, cts: dict,
                 hidden_dims=(256, 128), activation: str = "elu", obs_normalization: bool = False,
                 distribution_cfg: dict | None = None):
        super().__init__()
        self.obs_groups, self.image_groups = _split_groups(obs, obs_groups["actor"])
        self.teacher_groups, self.teacher_image_groups = _split_groups(obs, obs_groups["teacher"])
        if not self.obs_groups:
            raise ValueError("the student has no flat observation group")
        if list(obs_groups["teacher"]) == list(obs_groups["actor"]):
            raise ValueError("teacher-student training needs a teacher that observes more than the student")
        self.obs_dim = sum(int(obs[g].shape[-1]) for g in self.obs_groups)
        self.teacher_dim = sum(int(obs[g].shape[-1]) for g in self.teacher_groups)
        cnn_cfg = dict(cts.get("cnn_cfg") or {})

        def images(groups):
            out = []
            for g in groups:
                if g not in cnn_cfg:
                    raise ValueError(f"image group {g!r} has no encoder configuration")
                out.append({"group": g, "shape": [int(v) for v in obs[g].shape[1:]], "cnn_cfg": dict(cnn_cfg[g])})
            return out

        self.images, self.teacher_images = images(self.image_groups), images(self.teacher_image_groups)
        self.obs_normalization = bool(obs_normalization)
        self.obs_normalizer = EmpiricalNormalization(self.obs_dim) if obs_normalization else nn.Identity()
        self.teacher_normalizer = EmpiricalNormalization(self.teacher_dim) if obs_normalization else nn.Identity()
        latent = int(cts["latent_dim"])
        self.cts_teacher = N.Encoder(self.teacher_dim, self.teacher_images, cts["teacher_hidden_dims"], latent,
                                     activation)
        self.cts_student = N.Encoder(self.obs_dim, self.images, cts["student_hidden_dims"], latent, activation)
        head = [int(i) for i in cts["head_index"]]
        if not head or max(head) >= self.obs_dim:
            raise ValueError(f"the head columns {head[:4]}... do not fit the {self.obs_dim}-wide student observation")
        self.register_buffer(N.HEAD_INDEX, torch.as_tensor(head, dtype=torch.long))
        cfg = dict(distribution_cfg or {"class_name": "GaussianDistribution"})
        dist_class = resolve_callable(cfg.pop("class_name"))
        self.distribution = dist_class(output_dim, **cfg)
        self.hidden_dims = [int(h) for h in hidden_dims]
        self.activation = str(activation)
        # Registered last: the launcher's output-scale and std helpers take the last Linear as the action layer.
        self.cts_head = N.build_mlp(latent + len(head), self.distribution.input_dim, self.hidden_dims, activation)
        self.distribution.init_mlp_weights(self.cts_head)

    # -- latents -------------------------------------------------------------------------------------------------
    def _student_flat(self, obs):
        return self.obs_normalizer(torch.cat([obs[g] for g in self.obs_groups], dim=-1))

    def student_latent(self, obs, flat=None):
        flat = self._student_flat(obs) if flat is None else flat
        return self.cts_student(flat, [obs[g] for g in self.image_groups])

    def teacher_latent(self, obs):
        flat = self.teacher_normalizer(torch.cat([obs[g] for g in self.teacher_groups], dim=-1))
        return self.cts_teacher(flat, [obs[g] for g in self.teacher_image_groups])

    def student_parameters(self):
        return self.cts_student.parameters()

    # -- MLPModel interface --------------------------------------------------------------------------------------
    def forward(self, obs, masks=None, hidden_state=None, stochastic_output: bool = False):
        flat = self._student_flat(obs)
        z_student = self.student_latent(obs, flat)
        if P.STUDENT_KEY in obs.keys():
            on_student = obs[P.STUDENT_KEY] > 0.5
            z = torch.where(on_student, z_student.detach(), self.teacher_latent(obs))
        else:
            z = z_student  # evaluation and deployment: the student acts
        out = self.cts_head(torch.cat([z, flat.index_select(-1, self.cts_head_index)], dim=-1))
        if stochastic_output:
            self.distribution.update(out)
            return self.distribution.sample()
        return self.distribution.deterministic_output(out)

    def reset(self, dones=None, hidden_state=None):
        pass

    def get_hidden_state(self):
        return None

    def detach_hidden_state(self, dones=None):
        pass

    @property
    def output_mean(self):
        return self.distribution.mean

    @property
    def output_std(self):
        return self.distribution.std

    @property
    def output_entropy(self):
        return self.distribution.entropy

    @property
    def output_distribution_params(self):
        return self.distribution.params

    def get_output_log_prob(self, outputs):
        return self.distribution.log_prob(outputs)

    def get_kl_divergence(self, old_params, new_params):
        return self.distribution.kl_divergence(old_params, new_params)

    def update_normalization(self, obs):
        if self.obs_normalization:
            self.obs_normalizer.update(torch.cat([obs[g] for g in self.obs_groups], dim=-1))
            self.teacher_normalizer.update(torch.cat([obs[g] for g in self.teacher_groups], dim=-1))

    def as_jit(self):
        raise NotImplementedError("a teacher-student actor exports its student through onnx_export")

    def as_onnx(self, verbose: bool = False):
        raise NotImplementedError("a teacher-student actor exports its student through onnx_export")


class UnitportCTSPPO(UnitportPPO):
    """PPO with a concurrent teacher and student; learning-rate groups and grouped advantages still apply."""

    unitport_cts = True

    def __init__(self, actor, critic, storage, *, cts: dict, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        if not isinstance(actor, CTSActor):
            raise TypeError("UnitportCTSPPO trains a CTSActor")
        if self.rnd is not None or self.symmetry is not None:
            raise ValueError("teacher-student training runs without curiosity (RND) and symmetry augmentation")
        if self.normalize_advantage_per_mini_batch:
            raise ValueError("teacher-student training weights the student's advantages per rollout; "
                             "normalize_advantage_per_mini_batch must be off")
        self.cts = dict(cts)
        self.cts_optimizer = torch.optim.Adam(actor.student_parameters(), lr=float(cts["student_learning_rate"]))
        self._cts_iteration = 0
        self._cts_n_student = 0
        self._cts_weight = 0.0
        self._cts_mask = None
        self._cts_latent_last = None

    @staticmethod
    def construct_algorithm(obs: TensorDict, env, cfg: dict, device: str):
        # Works on copies (rsl_rl 5.5 resolve_class semantics; 5.0 popped in place): the runner keeps its cfg.
        alg_cfg, actor_cfg, critic_cfg = (copy.deepcopy(cfg[k]) for k in ("algorithm", "actor", "critic"))
        alg_class = resolve_callable(alg_cfg.pop("class_name"))
        actor_cfg.pop("class_name", None)
        critic_class = resolve_callable(critic_cfg.pop("class_name"))
        cts = P.check_plan(alg_cfg.pop("cts", None))
        cts["head_index"] = [int(i) for i in alg_cfg.pop("cts_head_index")]
        if alg_cfg.get("rnd_cfg") or alg_cfg.get("symmetry_cfg"):
            raise ValueError("teacher-student training runs without curiosity (RND) and symmetry augmentation")
        if alg_cfg.pop("share_cnn_encoders", None):
            raise ValueError("teacher-student training keeps the critic's encoders apart from the student's")
        cfg["obs_groups"] = resolve_obs_groups(obs, cfg["obs_groups"], ["actor", "critic", "teacher"])
        actor = CTSActor(obs, cfg["obs_groups"], env.num_actions, cts=cts, **actor_cfg).to(device)
        print(f"Actor Model (teacher-student): {actor}")
        critic = critic_class(obs, cfg["obs_groups"], "critic", 1, **critic_cfg).to(device)
        print(f"Critic Model: {critic}")
        template = obs.clone()
        template[P.STUDENT_KEY] = torch.zeros(env.num_envs, 1, device=template.device)
        storage = RolloutStorage("rl", env.num_envs, cfg["num_steps_per_env"], template, [env.num_actions], device)
        alg = alg_class(actor, critic, storage, device=device, cts=cts, **alg_cfg, multi_gpu_cfg=cfg["multi_gpu"])
        if hasattr(alg, "compile"):  # rsl_rl >= 5.5
            alg.compile(cfg.get("torch_compile_mode"))
        return alg

    # -- schedule ------------------------------------------------------------------------------------------------
    def cts_set_iteration(self, iteration: int) -> None:
        """The learning iteration the next rollout belongs to (the launcher calls it after a checkpoint load)."""
        self._cts_iteration = max(0, int(iteration))

    def _cts_refresh(self, num_envs: int, device) -> None:
        self._cts_n_student = P.student_count(self.cts, num_envs, self._cts_iteration)
        self._cts_weight = P.schedule(self.cts, self._cts_iteration)
        mask = torch.zeros(num_envs, 1, device=device)
        mask[: self._cts_n_student] = 1.0
        self._cts_mask = mask

    # -- PPO hooks -----------------------------------------------------------------------------------------------
    def act(self, obs: TensorDict) -> torch.Tensor:
        if self.storage.step == 0 or self._cts_mask is None:
            self._cts_refresh(int(obs.batch_size[0]), self.device)
        obs = obs.copy()
        obs[P.STUDENT_KEY] = self._cts_mask
        return super().act(obs)

    def compute_returns(self, obs: TensorDict) -> None:
        super().compute_returns(obs)
        # A student row's clipped surrogate scales with its (non-negative) advantage, so weighting the advantage
        # weights that row's policy loss exactly; values and returns are untouched.
        if self._cts_n_student:
            self.storage.advantages[:, : self._cts_n_student] *= self._cts_weight

    def update(self) -> dict:
        losses = super().update()
        losses["cts_latent"] = self._cts_latent_last = self._cts_latent_update()
        n_envs = int(self._cts_mask.shape[0]) if self._cts_mask is not None else 1
        losses["cts_student_share"] = self._cts_n_student / float(n_envs)
        losses["cts_student_weight"] = float(self._cts_weight)
        self._cts_iteration += 1
        return losses

    def _cts_latent_update(self) -> float:
        """The student encoder against the teacher's latent (stop-gradient) over the whole rollout."""
        st = self.storage
        actor = getattr(self, "_raw_actor", self.actor)  # rsl_rl >= 5.5 may hold a compiled wrapper in .actor
        flat_obs = st.observations.flatten(0, 1)
        total = int(flat_obs.batch_size[0])
        size = max(1, total // self.num_mini_batches)
        coef = float(self.cts["latent_coef"])
        mean, count = 0.0, 0
        for _ in range(self.num_learning_epochs):
            order = torch.randperm(total, device=self.device)
            for start in range(0, size * self.num_mini_batches, size):
                batch = flat_obs[order[start:start + size]]
                with torch.no_grad():
                    target = actor.teacher_latent(batch)
                loss = coef * (actor.student_latent(batch) - target).pow(2).sum(dim=-1).mean()
                self.cts_optimizer.zero_grad()
                loss.backward()
                if self.is_multi_gpu:
                    for p in actor.student_parameters():
                        if p.grad is not None:
                            torch.distributed.all_reduce(p.grad, op=torch.distributed.ReduceOp.SUM)
                            p.grad /= self.gpu_world_size
                nn.utils.clip_grad_norm_(actor.student_parameters(), self.max_grad_norm)
                self.cts_optimizer.step()
                # The PPO optimizer also holds these parameters; it must never see the latent loss's gradients.
                self.cts_optimizer.zero_grad(set_to_none=True)
                mean += float(loss.item())
                count += 1
        return mean / max(1, count)

    def save(self) -> dict:
        out = super().save()
        out["cts_optimizer_state_dict"] = self.cts_optimizer.state_dict()
        return out

    def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
        if (load_cfg is None or load_cfg.get("actor")) and not N.is_cts_state(loaded_dict.get("actor_state_dict") or {}):
            raise ValueError("a teacher-student run starts only from a teacher-student checkpoint; this one holds a "
                             "standard actor (start New, or train it as a standard PPO run)")
        resumed = super().load(loaded_dict, load_cfg, strict)
        if (load_cfg is None or load_cfg.get("optimizer")) and "cts_optimizer_state_dict" in loaded_dict:
            self.cts_optimizer.load_state_dict(loaded_dict["cts_optimizer_state_dict"])
        return resumed
