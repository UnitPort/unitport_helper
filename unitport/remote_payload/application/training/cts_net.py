"""cts_net -- the networks of a concurrent teacher-student run (``paradigm: cts``), shared by training and export.

Contract: knowledges/sensors_design.md §22 continuation 11. Torch only; rsl_rl is imported only for a LiDAR image
encoder (its ``CNN``, the same module a CNN actor uses), so the exporter rebuilds exactly what trained.

* ``Encoder`` -- flat observation (+ optional images through rsl_rl CNNs) -> MLP -> L2-normalised latent;
* ``StudentPolicy`` -- the student encoder and the shared action head: the deployable actor, taking the NORMALISED
  policy observation (``obs``) then its LiDAR images (``img0`` .. ``img3``) and returning the action mean;
* ``FoldedStudent`` -- the student with the run's observation normaliser in front as constants;
* ``student_from_state`` -- a ``StudentPolicy`` from a checkpoint's actor state and the run record
  (``cts_plan.RUN_RECORD``); the teacher's weights are never read.

State-dict prefixes of the training actor (``cts_ppo.CTSActor``): ``cts_teacher.*``, ``cts_student.*``,
``cts_head.*`` and the buffer ``cts_head_index``; its observation normaliser is ``obs_normalizer.*`` (the student's
flat observation, the one an exported policy is fed) and the teacher's is ``teacher_normalizer.*``.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

import torch
from torch import nn
from torch.nn import functional as F

TEACHER = "cts_teacher."
STUDENT = "cts_student."
HEAD = "cts_head."
HEAD_INDEX = "cts_head_index"
MAX_IMAGES = 4

_ACTIVATIONS: Dict[str, Callable[[], nn.Module]] = {
    "elu": nn.ELU, "selu": nn.SELU, "relu": nn.ReLU, "lrelu": nn.LeakyReLU, "leaky_relu": nn.LeakyReLU,
    "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "softplus": nn.Softplus, "gelu": nn.GELU, "swish": nn.SiLU,
    "silu": nn.SiLU, "mish": nn.Mish, "identity": nn.Identity,
}


def activation(name: str) -> nn.Module:
    key = str(name or "elu").lower()
    if key not in _ACTIVATIONS:
        raise ValueError(f"teacher-student training has no activation {name!r}; use one of {sorted(_ACTIVATIONS)}")
    return _ACTIVATIONS[key]()


def build_mlp(in_dim: int, out_dim: int, hidden: Sequence[int], act: str) -> nn.Sequential:
    """Linear / activation pairs, then a final Linear (indices 0, 2, 4 ... hold the Linears)."""
    layers: List[nn.Module] = []
    last = int(in_dim)
    for width in hidden:
        layers += [nn.Linear(last, int(width)), activation(act)]
        last = int(width)
    layers.append(nn.Linear(last, int(out_dim)))
    return nn.Sequential(*layers)


def _cnn(image: Mapping[str, Any]) -> nn.Module:
    from rsl_rl.modules import CNN
    c, h, w = (int(v) for v in image["shape"])
    cnn = CNN(input_dim=(h, w), input_channels=c, **dict(image["cnn_cfg"]))
    if cnn.output_channels is not None:
        raise ValueError(f"the encoder of {image['group']!r} must flatten its output")
    return cnn


class Encoder(nn.Module):
    """``(flat, [images]) -> unit-length latent``."""

    def __init__(self, in_dim: int, images: Sequence[Mapping[str, Any]], hidden: Sequence[int], latent_dim: int,
                 act: str):
        super().__init__()
        if len(images) > MAX_IMAGES:
            raise ValueError(f"an encoder takes at most {MAX_IMAGES} LiDAR images, got {len(images)}")
        self.cnns = nn.ModuleList([_cnn(i) for i in images])
        width = int(in_dim) + sum(int(c.output_dim) for c in self.cnns)
        self.mlp = build_mlp(width, latent_dim, hidden, act)

    def forward(self, flat: torch.Tensor, images: Sequence[torch.Tensor]) -> torch.Tensor:
        parts = [flat] + [cnn(x) for cnn, x in zip(self.cnns, images)]
        return F.normalize(self.mlp(torch.cat(parts, dim=-1)), dim=-1)


class StudentPolicy(nn.Module):
    """The exported actor: ``action_mean = head([student_latent(obs, images), obs[head_index]])``."""

    unitport_cts_student = True

    def __init__(self, encoder: Encoder, head: nn.Sequential, head_index: torch.Tensor, n_images: int):
        super().__init__()
        self.cts_student = encoder
        self.cts_head = head
        self.register_buffer(HEAD_INDEX, head_index.to(torch.long).clone())
        self.n_images = int(n_images)

    # Explicit image inputs, never *args: torch.export maps each input to its own dynamic axes.
    def forward(self, obs, img0=None, img1=None, img2=None, img3=None):
        imgs = (img0, img1, img2, img3)[:self.n_images]
        z = self.cts_student(obs, imgs)
        return self.cts_head(torch.cat([z, obs.index_select(-1, self.cts_head_index)], dim=-1))


class FoldedStudent(nn.Module):
    """``StudentPolicy`` fed raw observations: ``(obs - obs_mean) / obs_den`` first (policy_checkpoint's fold)."""

    unitport_folded_normalizer = True
    unitport_cts_student = True

    def __init__(self, inner: StudentPolicy, mean: torch.Tensor, den: torch.Tensor):
        super().__init__()
        self.inner = inner
        self.register_buffer("obs_mean", mean)
        self.register_buffer("obs_den", den)

    def forward(self, obs, img0=None, img1=None, img2=None, img3=None):
        return self.inner((obs - self.obs_mean) / self.obs_den, img0, img1, img2, img3)


def _strip(state: Mapping[str, Any], prefix: str) -> Dict[str, Any]:
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


def is_cts_state(state: Mapping[str, Any]) -> bool:
    return any(str(k).startswith(HEAD) for k in state)


def student_from_state(state: Mapping[str, Any], record: Mapping[str, Any],
                       replace_pool: Optional[Callable[[nn.Module], None]] = None) -> StudentPolicy:
    """The student and the head loaded strictly from the actor state; the record gives the shapes the weights
    cannot (encoder strides, which columns feed the head). ``replace_pool`` adapts a CNN for export."""
    plan = record["plan"]
    images = list(record.get("images") or [])
    act = str(record.get("activation") or "elu")
    encoder = Encoder(int(record["obs_dim"]), images, plan["student_hidden_dims"], int(plan["latent_dim"]), act)
    enc_sd = _strip(state, STUDENT)
    if not enc_sd:
        raise ValueError("the checkpoint holds no teacher-student student encoder (cts_student.*)")
    encoder.load_state_dict(enc_sd, strict=True)
    head_index = torch.as_tensor(list(record["head_index"]), dtype=torch.long)
    saved = state.get(HEAD_INDEX)
    if not isinstance(saved, torch.Tensor) or not torch.equal(saved.to(torch.long).cpu(), head_index):
        raise ValueError("the run record's head columns disagree with the checkpoint's cts_head_index")
    head = build_mlp(int(plan["latent_dim"]) + len(head_index), int(record["action_dim"]),
                     record["head_hidden_dims"], act)
    head.load_state_dict(_strip(state, HEAD), strict=True)
    if replace_pool is not None:
        for cnn in encoder.cnns:
            replace_pool(cnn)
    return StudentPolicy(encoder, head, head_index, len(images)).eval()


def fold(module: StudentPolicy, mean: torch.Tensor, den: torch.Tensor) -> FoldedStudent:
    return FoldedStudent(module, mean, den).eval()
