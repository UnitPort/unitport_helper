# SPDX-FileCopyrightText: 2026 SU CHANG
# SPDX-License-Identifier: Apache-2.0

"""Convert an Isaac Lab / RSL-RL checkpoint to a self-contained ``policy.onnx``.

Background
----------
RSL-RL's ``OnPolicyRunner.save()`` writes checkpoints as PyTorch zip-format
state dicts (``{actor_state_dict, critic_state_dict, optimizer_state_dict,
iter, infos}``). The Isaac Lab ``play.py`` script normally re-exports the
actor to ONNX via ``torch.onnx.export`` so the bundle can be replayed
without depending on Isaac Lab at inference time.

When that subprocess export step fails for any reason — wrong CWD, Kit
boot failure, modified project layout — the bundle silently ends up
with the raw ``model_*.pt`` and a manifest claiming ``inference_backend:
onnx``. ``onnxruntime`` then chokes on the protobuf parse and the user
sees ``[ONNXRuntimeError] : 7 : INVALID_PROTOBUF`` at replay time.

This module reproduces the conversion **in-process inside UnitPort's own
venv** (which has torch but not rsl_rl), so the import path no longer
depends on Isaac Lab being usable. The result is a small, self-contained
``policy.onnx`` file that the existing ONNXEngine loads natively.

Supported checkpoint formats
----------------------------
Recognised by ``policy_checkpoint.load_actor`` (the one loader the export and
the distillation teachers share): the two flavours below plus an rsl_rl
``Distillation`` student (``student_state_dict``, the MLPModel layout of 1).
Auto-detected by inspecting the top-level keys of the checkpoint dict:

1. **Standard ``OnPolicyRunner`` + ``MLPModel``** (Isaac Lab default)::

       {actor_state_dict, critic_state_dict, optimizer_state_dict, iter, infos}

   with actor keys ``mlp.0.weight``, ``mlp.0.bias``, ``mlp.2.weight`` …
   (odd indices are activations with no params).

2. **AMP ``AMPOnPolicyRunner`` + ``ActorCritic``** (AMP-PPO, vendored
   in ``src/system/training/amp/runners``)::

       {model_state_dict, optimizer_state_dict, discriminator_state_dict,
        amp_normalizer, iter, infos}

   where ``model_state_dict`` holds an ``ActorCritic`` whose actor keys
   are ``actor.0.weight``, ``actor.0.bias``, ``actor.2.weight`` …
   (same alternating Linear/Act layout, different prefix).

Both flavours reduce to a single ``nn.Sequential`` of ``Linear`` layers
separated by an activation, so after stripping the leading
``mlp.`` / ``actor.`` prefix we can load the same flat key set into a
freshly built MLP and export.

Source of truth for dims
------------------------
We infer ``obs_dim``, ``action_dim``, and ``hidden_dims`` **from the
saved tensor shapes**, not from ``params/agent.yaml``. Rationale: the
AMP-PPO path uses our vendored ``ActorCritic`` but Isaac Lab still
serializes an ``RslRlOnPolicyRunnerCfg`` dataclass that reflects its
default ``MLPModel`` config, producing an ``agent.yaml`` whose
``actor.hidden_dims`` do not match the runner that actually ran. The
tensors are always correct; the YAML is only consulted for the
activation function (with an ``"elu"`` fallback).

An actor trained with ``obs_normalization=True`` (an rsl_rl model, or the AMP
ActorCritic built with its optional normalizer) has its
``EmpiricalNormalization`` folded into the graph as constants
(``policy_checkpoint.fold_actor_normalizer``): the exported policy takes
raw observations, and the export proof declares the folded layer.

Limitations
-----------
- A CNN actor trained with ``obs_normalization=True`` is refused
  (``policy_export_normalizer_layout_unsupported``): its normalizer covers
  only the 1-D part of the observation, which no consumer declares yet.
- Only deterministic inference is exported (the actor's mean output).
  The Gaussian std is exploration noise used at training time — replay
  always wants the deterministic mean, which is what the MLP's last
  Linear layer outputs directly.
"""

from __future__ import annotations

import inspect
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Writing the file — with the weights INSIDE it
# ---------------------------------------------------------------------------
#
# A POLICY THAT NAMES A FILE NOBODY CARRIES IS AN EMPTY POLICY.
#
# Measured 2026-09-13 on the training box (torch 2.10.0+cu130) and on the dev
# machine (torch 2.11.0+cu128): ``torch.onnx.export`` now defaults to
# ``dynamo=True`` AND ``external_data=True``, so every initializer is written
# into a SIDECAR named ``<file>.data`` and the ``.onnx`` itself is a ~2 KB
# graph that references it BY THAT FILE NAME. ``bundle_finalizer`` exports into
# ``.finalize_<run_id>.onnx.tmp``, reads the ``.onnx`` bytes and removes the
# temp file — so on such a torch the ``policy.onnx`` inside every bundle holds
# no weights at all and points at a path that never left the trainer.
#
# What a user sees is at the far end of the chain, in the simulator:
#
#     Can't create a session. ERROR_CODE: 1, ERROR_MESSAGE: Deserialize tensor
#     0.bias failed. Failed to load external data file
#     ".finalize_run-....onnx.tmp.data", error: Module.MountedFiles is not
#     available.
#
# ``0.bias`` is this module's own ``nn.Sequential`` key and the file name is
# this repo's own temp name — nothing about the run, the checkpoint or the
# simulator is involved, and training itself is unaffected, which is why this
# rode out a full run that reported success.
#
# So the flag is asked for BY NAME. It is also CHECKED afterwards, because a
# version-gated kwarg is exactly the shape of a fix that goes quietly wrong on
# a machine carrying a different wheel — this repo has already shipped one such
# compensation against a newton it was not running on. The criterion here is a
# property of the FILE, so it still holds on a torch that ignores the flag,
# renames it, or changes the default back.


def external_data_refs(onnx_path: Path) -> List[str]:
    """What this ONNX file keeps OUTSIDE itself. Empty means self-contained.

    Self-contained is the only shape a bundle may ship: a policy travels to a
    browser simulator, to the local helper and to a robot, and not one of them
    carries a sidecar next to it.

    Uses the ``onnx`` package when it is importable, because it can NAME the
    tensors that were left out. Without it — and as a second reading with it —
    the sidecar is its own evidence: torch names it after the model file and
    writes it beside it. Both readings are kept because either can stand alone:
    a sidecar nobody references is litter in the run directory, and a reference
    with no sidecar is the defect above.
    """
    onnx_path = Path(onnx_path)
    sidecar = onnx_path.with_name(onnx_path.name + ".data")
    named: List[str] = []
    try:
        import onnx  # noqa: PLC0415
    except Exception:  # noqa: BLE001 - an absent package is not a verdict
        pass
    else:
        model = onnx.load(str(onnx_path), load_external_data=False)
        named = [t.name for t in model.graph.initializer
                 if t.data_location == onnx.TensorProto.EXTERNAL]
        if named:
            return named
    if sidecar.exists() or sidecar.name.encode("utf-8") in onnx_path.read_bytes():
        named = [sidecar.name]
    return named


def match_torch_gru_semantics(onnx_path: Path) -> int:
    """Make an exported GRU compute what ``torch.nn.GRU`` computed. Returns the
    number of nodes repaired.

    A GRU has two published formulations and they are NOT the same function.
    PyTorch uses ``n = tanh(W_in x + b_in + r * (W_hn h + b_hn))`` — the bias
    INSIDE the reset product — which is ONNX's ``linear_before_reset=1``.
    ``torch.onnx.export`` emits **0**, the other one, over the very same
    weights. Measured 2026-09-13 (torch 2.11.0, onnxruntime 1.30, a 2-layer
    GRU actor fed a non-zero hidden state): as exported, the action differs
    from the trained actor by 3.8e-3 and the hidden state it carries forward by
    4.4e-2; with the attribute set to 1 both fall to 3e-8. An LSTM exports
    exactly (4.5e-8, measured the same day) and is left alone.

    A policy that quietly computes a different function is worse than one that
    refuses to load — nothing downstream can detect it, and it drifts further
    every step because the wrong hidden state is fed back in. Only the
    ATTRIBUTE is rewritten: the weights the exporter laid down are already the
    ones both formulations read.
    """
    onnx_path = Path(onnx_path)
    if b"GRU" not in onnx_path.read_bytes():
        return 0
    try:
        import onnx  # noqa: PLC0415
        from onnx import helper  # noqa: PLC0415
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "this policy carries a GRU and the `onnx` package cannot be "
            "imported here, so the one attribute that decides whether it "
            "computes what was trained cannot be read. Refusing to ship an "
            "unverified recurrent policy."
        ) from exc
    model = onnx.load(str(onnx_path))
    fixed = 0
    for node in model.graph.node:
        if node.op_type != "GRU":
            continue
        for att in node.attribute:
            if att.name == "linear_before_reset":
                if att.i != 1:
                    att.i = 1
                    fixed += 1
                break
        else:
            node.attribute.append(helper.make_attribute("linear_before_reset", 1))
            fixed += 1
    if fixed:
        onnx.save(model, str(onnx_path))
    return fixed


def export_self_contained(module, inputs, onnx_out_path: Path,
                          **export_kwargs) -> None:
    """``torch.onnx.export``, refusing to leave any weight out of the file.

    Every ONNX this package writes goes through here. On failure it removes
    both the model and the sidecar: a graph with no weights loads far enough
    to look like a policy, and this repo has already paid for one of those.
    """
    import torch  # noqa: PLC0415

    onnx_out_path = Path(onnx_out_path)
    onnx_out_path.parent.mkdir(parents=True, exist_ok=True)
    sidecar = onnx_out_path.with_name(onnx_out_path.name + ".data")

    asked = "external_data" in inspect.signature(torch.onnx.export).parameters
    if asked:
        export_kwargs["external_data"] = False

    def _refuse_if_external() -> None:
        refs = external_data_refs(onnx_out_path)
        if not refs:
            return
        for stale in (onnx_out_path, sidecar):
            try:
                stale.unlink()
            except OSError:
                pass
        raise RuntimeError(
            "torch %s wrote this policy's weights OUTSIDE the ONNX file "
            "(%d initializer(s), e.g. %s) %s. A bundle ships ONE file: a "
            "sidecar reaches neither the browser simulator nor any deploy "
            "target, and the policy would load with no weights at all."
            % (torch.__version__, len(refs), ", ".join(refs[:3]),
               "even though external_data=False was requested" if asked
               else "and this torch is too old to accept external_data=False")
        )

    with torch.no_grad():
        torch.onnx.export(module, inputs, str(onnx_out_path), **export_kwargs)
    _refuse_if_external()

    fixed = match_torch_gru_semantics(onnx_out_path)
    if fixed:
        # The rewrite goes through `onnx.save`, which has its own opinion about
        # external data, so the file is read again rather than assumed.
        _refuse_if_external()
        log.info(
            "Set linear_before_reset=1 on %d GRU node(s) in %s so the exported "
            "policy computes what torch.nn.GRU computed.", fixed, onnx_out_path,
        )


# ---------------------------------------------------------------------------
# MLP reconstruction
# ---------------------------------------------------------------------------

def _activation_module(name: str):
    import torch.nn as nn

    key = (name or "elu").strip().lower()
    table = {
        "elu":        nn.ELU,
        "relu":       nn.ReLU,
        "tanh":       nn.Tanh,
        "leaky_relu": nn.LeakyReLU,
        "selu":       nn.SELU,
        "gelu":       nn.GELU,
        "silu":       nn.SiLU,
        "swish":      nn.SiLU,
        "sigmoid":    nn.Sigmoid,
    }
    cls = table.get(key)
    if cls is None:
        raise ValueError(
            f"Unsupported activation '{name}'. Supported: {sorted(table)}"
        )
    return cls()


def _build_actor_mlp(
    input_dim: int,
    output_dim: int,
    hidden_dims: List[int],
    activation: str,
):
    """Mirror rsl_rl ``MLPModel.mlp`` exactly: ``Linear, Act, Linear, Act, ...``.

    The resulting ``nn.Sequential`` has parameter keys ``0.weight, 0.bias,
    2.weight, 2.bias, ..., {2*N}.weight, {2*N}.bias`` — i.e. odd indices
    are activations with no params. This matches the layout the rsl_rl
    state dict expects after stripping the ``mlp.`` prefix.
    """
    import torch.nn as nn

    layers: List[nn.Module] = []
    prev = input_dim
    for h in hidden_dims:
        layers.append(nn.Linear(prev, h))
        layers.append(_activation_module(activation))
        prev = h
    layers.append(nn.Linear(prev, output_dim))
    return nn.Sequential(*layers)


def _extract_actor_mlp_state_dict(
    ckpt: Dict[str, Any],
) -> Tuple[Dict[str, Any], str]:
    """Locate the actor sub–state-dict inside a checkpoint and normalise its keys.

    Returns ``(stripped_state_dict, format_name)``: flat ``nn.Sequential`` keys (``"0.weight"`` …) for an MLP actor,
    ``rnn.*`` + ``mlp.*`` for a recurrent one. Kept for callers of the old name; the recognition itself is
    ``policy_checkpoint.actor_weights`` (rsl_rl modular, AMP ActorCritic, rsl_rl Distillation student), the one
    reader ``policy_checkpoint.load_actor`` and this exporter share.

    Raises ``ValueError`` if no known format is detected.
    """
    from application.training.policy_checkpoint import actor_weights
    return actor_weights(ckpt)


def _infer_dims_from_stripped_sd(
    stripped_sd: Dict[str, Any],
) -> Tuple[int, List[int], int]:
    """Infer ``(obs_dim, hidden_dims, action_dim)`` from a flat MLP state dict.

    The state dict is expected to use ``nn.Sequential`` indexing where
    Linears sit at even indices (0, 2, 4, …) and activations at odd
    indices (no params). We scan every ``{i}.weight`` key, sort by
    index, and reconstruct the layer sizes from the tensor shapes. The
    checkpoint tensors are the ground truth; callers should not pass
    hidden_dims from config because it may disagree (see module docstring).
    """
    linear_indices: List[int] = []
    for k in stripped_sd:
        if not k.endswith(".weight"):
            continue
        head = k.split(".", 1)[0]
        try:
            linear_indices.append(int(head))
        except ValueError:
            continue
    if not linear_indices:
        raise KeyError(
            "No '{i}.weight' Linear keys in stripped actor state dict — "
            f"got keys {list(stripped_sd.keys())}"
        )
    linear_indices = sorted(set(linear_indices))

    # Pull (out, in) shapes per Linear layer in order.
    shapes: List[Tuple[int, int]] = []
    for idx in linear_indices:
        w = stripped_sd[f"{idx}.weight"]
        if w.ndim != 2:
            raise ValueError(
                f"Expected 2-D Linear weight at index {idx}, got shape {tuple(w.shape)}"
            )
        shapes.append((int(w.shape[0]), int(w.shape[1])))

    # Consistency: out_dim[i] must equal in_dim[i+1].
    for i in range(len(shapes) - 1):
        if shapes[i][0] != shapes[i + 1][1]:
            raise ValueError(
                f"Linear layer shape mismatch between index {linear_indices[i]} "
                f"(out={shapes[i][0]}) and {linear_indices[i + 1]} "
                f"(in={shapes[i + 1][1]}) — state dict is inconsistent"
            )

    obs_dim = shapes[0][1]
    action_dim = shapes[-1][0]
    hidden_dims = [out for out, _ in shapes[:-1]]
    return obs_dim, hidden_dims, action_dim


# ---------------------------------------------------------------------------
# Recurrent actor reconstruction (缺口①)
# ---------------------------------------------------------------------------

def _detect_recurrent(stripped_sd: Dict[str, Any]) -> bool:
    """True iff the stripped actor state dict carries an RNN memory cell.

    The vendored ``ActorCriticRecurrent`` (C5) puts the whole actor under the
    ``actor.`` namespace, so after the exporter strips that prefix the
    recurrent keys appear as ``rnn.weight_ih_l0`` / ``mlp.0.weight`` …
    (standard torch nn.GRU/LSTM param names). Presence of ``rnn.weight_ih_l0``
    is the discriminator.
    """
    return any(k.startswith("rnn.") and k.endswith("weight_ih_l0") for k in stripped_sd)


def _infer_recurrent_spec(stripped_sd: Dict[str, Any]) -> Dict[str, Any]:
    """Infer ``(rnn_type, input_size, hidden_size, num_layers, hidden_dims,
    action_dim, activation-agnostic)`` from a recurrent actor's tensor shapes.

    Fail-loud (§8): inconsistent / unrecognised RNN gate ratio raises rather
    than guessing — a wrong rebuild would silently export a broken policy.
    """
    ih0 = stripped_sd.get("rnn.weight_ih_l0")
    hh0 = stripped_sd.get("rnn.weight_hh_l0")
    if ih0 is None or hh0 is None:
        raise ValueError(
            "recurrent actor missing rnn.weight_ih_l0 / rnn.weight_hh_l0 — "
            f"cannot rebuild. Keys: {sorted(stripped_sd)}"
        )
    gates_h, input_size = int(ih0.shape[0]), int(ih0.shape[1])
    hidden_size = int(hh0.shape[1])
    if hidden_size <= 0 or gates_h % hidden_size != 0:
        raise ValueError(
            f"recurrent actor rnn shapes inconsistent: weight_ih_l0={tuple(ih0.shape)}, "
            f"weight_hh_l0={tuple(hh0.shape)} (gates*H={gates_h} not a multiple of H={hidden_size})"
        )
    ratio = gates_h // hidden_size
    rnn_type = {3: "gru", 4: "lstm"}.get(ratio)
    if rnn_type is None:
        raise ValueError(
            f"recurrent actor RNN gate ratio {ratio} (gates*H/H) is neither GRU(3) "
            f"nor LSTM(4) — unsupported cell type, refusing to guess."
        )
    num_layers = 0
    while f"rnn.weight_ih_l{num_layers}" in stripped_sd:
        num_layers += 1
    # MLP head dims from the mlp.* subset (re-use the flat-Sequential inferer).
    mlp_sd = {k[len("mlp."):]: v for k, v in stripped_sd.items() if k.startswith("mlp.")}
    if not mlp_sd:
        raise ValueError("recurrent actor has no mlp.* head keys")
    mlp_in, hidden_dims, action_dim = _infer_dims_from_stripped_sd(mlp_sd)
    if mlp_in != hidden_size:
        raise ValueError(
            f"recurrent actor head input dim {mlp_in} != rnn hidden_size {hidden_size} "
            f"— state dict inconsistent"
        )
    return {
        "rnn_type": rnn_type,
        "input_size": input_size,
        "hidden_size": hidden_size,
        "num_layers": num_layers,
        "hidden_dims": hidden_dims,
        "action_dim": action_dim,
    }


def _build_recurrent_actor(stripped_sd: Dict[str, Any], activation: str):
    """Rebuild the vendored ``RecurrentActor`` from a stripped state dict and
    wrap it for export. Returns ``(export_module, spec)`` where export_module's
    ``forward`` takes ``(obs, h_in[, c_in])`` and returns ``(action, h_out[, c_out])``."""
    import torch.nn as nn
    from application.training.amp.algorithms.actor_critic_recurrent import RecurrentActor

    spec = _infer_recurrent_spec(stripped_sd)
    actor = RecurrentActor(
        num_obs=spec["input_size"],
        num_actions=spec["action_dim"],
        hidden_dims=spec["hidden_dims"],
        activation=activation,
        rnn_type=spec["rnn_type"],
        rnn_hidden_size=spec["hidden_size"],
        rnn_num_layers=spec["num_layers"],
    )
    actor.load_state_dict(stripped_sd, strict=True)
    actor.eval()

    if spec["rnn_type"] == "lstm":
        class _LSTMExport(nn.Module):
            def __init__(self, a): super().__init__(); self.a = a
            def forward(self, obs, h_in, c_in):
                mean, (h, c) = self.a(obs, (h_in, c_in))
                return mean, h, c
        module = _LSTMExport(actor)
    else:
        class _GRUExport(nn.Module):
            def __init__(self, a): super().__init__(); self.a = a
            def forward(self, obs, h_in):
                mean, h = self.a(obs, h_in)
                return mean, h
        module = _GRUExport(actor)
    module.eval()
    return module, spec


def _recurrent_export_io(spec: Dict[str, Any]):
    """Build dummy inputs + ONNX names/axes for a recurrent actor export."""
    import torch
    L, H = spec["num_layers"], spec["hidden_size"]
    obs = torch.zeros(1, spec["input_size"], dtype=torch.float32)
    h_in = torch.zeros(L, 1, H, dtype=torch.float32)
    if spec["rnn_type"] == "lstm":
        c_in = torch.zeros(L, 1, H, dtype=torch.float32)
        inputs = (obs, h_in, c_in)
        in_names = ["obs", "h_in", "c_in"]
        out_names = ["action", "h_out", "c_out"]
        axes = {"obs": {0: "batch"}, "h_in": {1: "batch"}, "c_in": {1: "batch"},
                "action": {0: "batch"}, "h_out": {1: "batch"}, "c_out": {1: "batch"}}
    else:
        inputs = (obs, h_in)
        in_names = ["obs", "h_in"]
        out_names = ["action", "h_out"]
        axes = {"obs": {0: "batch"}, "h_in": {1: "batch"},
                "action": {0: "batch"}, "h_out": {1: "batch"}}
    return inputs, in_names, out_names, axes


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

CNN_RECORD = "unitport_cnn.json"


def _global_pool_cls():
    from torch import nn

    class _GlobalPool(nn.Module):
        def __init__(self, is_max: bool):
            super().__init__()
            self.is_max = is_max

        def forward(self, x):
            return x.amax(dim=(2, 3), keepdim=True) if self.is_max else x.mean(dim=(2, 3), keepdim=True)

    return _GlobalPool


def export_pools(cnn) -> None:
    """Swap a CNN's global pool to 1 x 1 for a max / mean over H and W: the reduction exports on every torch (the
    dynamo exporter has no adaptive_max_pool2d) and computes the same numbers. Used by every exported encoder."""
    from torch import nn

    _GlobalPool = _global_pool_cls()
    for name, child in list(cnn.named_children()):
        if isinstance(child, (nn.AdaptiveMaxPool2d, nn.AdaptiveAvgPool2d)) and tuple(child.output_size) == (1, 1):
            setattr(cnn, name, _GlobalPool(isinstance(child, nn.AdaptiveMaxPool2d)))


def _cnn_actor(ckpt: Dict[str, Any], record: Dict[str, Any], activation: str):
    """LDR-7: rebuild an rsl_rl CNNModel actor (deterministic mean) from its checkpoint and the launcher's record.

    The encoders are rsl_rl's own ``CNN`` built from the recorded kwargs, so the layer indices match the
    checkpoint's ``cnns.<group>.<i>.*`` keys; the head is the same ``mlp.*`` Sequential the MLP path loads.
    Inputs: ``obs`` (the 1-D groups, normalised outside the graph like the MLP path) then one image per group.
    """
    import torch
    from torch import nn
    from rsl_rl.modules import CNN

    actor_sd = ckpt["actor_state_dict"]
    images = record["images"]
    if not 1 <= len(images) <= 4:
        raise ValueError(f"a CNN actor takes 1 to 4 LiDAR images, the record names {len(images)}")
    cnns = nn.ModuleList()
    for img in images:
        c, h, w = img["shape"]
        cnn = CNN(input_dim=(h, w), input_channels=c, **img["cnn_cfg"])
        prefix = "cnns." + img["group"] + "."
        sd = {k[len(prefix):]: v for k, v in actor_sd.items() if k.startswith(prefix)}
        if not sd:
            raise ValueError(f"actor_state_dict has no {prefix}* keys for image group {img['group']!r}")
        cnn.load_state_dict(sd, strict=True)
        export_pools(cnn)
        cnns.append(cnn)
    mlp_sd = {k[len("mlp."):]: v for k, v in actor_sd.items() if k.startswith("mlp.")}
    in_dim, hidden_dims, action_dim = _infer_dims_from_stripped_sd(mlp_sd)
    latent = int(record["obs_dim_1d"]) + sum(int(c.output_dim) for c in cnns)
    if in_dim != latent:
        raise ValueError(f"CNN actor head takes {in_dim} inputs but obs ({record['obs_dim_1d']}) + encoder latents "
                         f"give {latent}; the record and the checkpoint disagree")
    mlp = _build_actor_mlp(in_dim, action_dim, hidden_dims, activation)
    mlp.load_state_dict(mlp_sd, strict=True)

    class _CnnActorExport(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnns, self.mlp = cnns, mlp

        # Explicit positional images (no *args): torch.export maps each input to its own dynamic axes.
        def forward(self, obs, img0, img1=None, img2=None, img3=None):
            imgs = (img0, img1, img2, img3)[:len(self.cnns)]
            return self.mlp(torch.cat([obs] + [cnn(x) for cnn, x in zip(self.cnns, imgs)], dim=-1))

    module = _CnnActorExport().eval()
    meta = {"obs_dim": int(record["obs_dim_1d"]), "action_dim": action_dim, "hidden_dims": hidden_dims,
            "activation": activation, "image_inputs": [{"name": i["group"], "shape": list(i["shape"])} for i in images]}
    return module, meta


def export_rsl_rl_actor_to_onnx(
    checkpoint_path: Path,
    agent_yaml_path: Path,
    onnx_out_path: Path,
) -> Dict[str, Any]:
    """Convert an rsl_rl actor checkpoint to a self-contained ``policy.onnx``.

    Returns a small dict with metadata used by the importer:
    ``{obs_dim, action_dim, hidden_dims, activation}``.

    Raises
    ------
    FileNotFoundError
        If the checkpoint is missing.
    ValueError
        If the checkpoint is neither a standard rsl_rl ``OnPolicyRunner``
        save nor an AMP ``AMPOnPolicyRunner`` save, or if its tensor
        shapes are internally inconsistent.
    """
    checkpoint_path = Path(checkpoint_path)
    agent_yaml_path = Path(agent_yaml_path)
    onnx_out_path = Path(onnx_out_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    # ── 1. Read activation (and opt. obs_normalization) from agent.yaml ─
    # Hidden dims are intentionally NOT read from here — see module
    # docstring. The AMP-PPO path writes an agent.yaml reflecting Isaac
    # Lab's default MLPModel config, not the runner that actually ran,
    # so trusting it would produce a wrong-sized MLP.
    activation = "elu"
    obs_norm = False
    agent = None
    if agent_yaml_path.is_file():
        import yaml
        try:
            from application.training.isaac_lab.manifest_parser import _IsaacLabEnvYamlLoader
            with agent_yaml_path.open("r", encoding="utf-8") as fh:
                agent = yaml.load(fh, Loader=_IsaacLabEnvYamlLoader)
        except Exception:
            with agent_yaml_path.open("r", encoding="utf-8") as fh:
                agent = yaml.safe_load(fh)
        if isinstance(agent, dict):
            actor_cfg = agent.get("actor") or {}
            activation = str(actor_cfg.get("activation") or "elu")
            obs_norm = bool(actor_cfg.get("obs_normalization", False))
    else:
        log.warning(
            "agent.yaml not found at %s — defaulting activation to 'elu'",
            agent_yaml_path,
        )

    if obs_norm:
        log.info("rsl_rl checkpoint at %s has obs_normalization=True; its normalizer is folded into the exported "
                 "graph (policy_checkpoint.fold_actor_normalizer), so consumers feed raw observations.", checkpoint_path)

    # ── 2. Load the checkpoint and rebuild its actor (policy_checkpoint.load_actor) ─────
    import torch
    from application.training.policy_checkpoint import (actor_source, export_normalizer_proof,
                                                        fold_actor_normalizer, load_actor)

    # WHY KEPT: checkpoint_path comes from the Export node consuming a freshly-
    # finished training run inside PROJECTS_DIR — trusted trainer artifact.
    # weights_only=True would reject the runner's legitimate Normalizer /
    # optimizer pickles. Plan P1-1.
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    record = None
    try:
        _family, _state = actor_source(ckpt)
    except ValueError as exc:
        raise ValueError(f"{checkpoint_path} {exc}") from exc
    from application.training import cts_net, cts_plan
    cts_record = None
    if _family != "amp" and cts_net.is_cts_state(_state):
        # LDR-8c: a teacher-student run exports its student only; the record gives what the weights cannot.
        _rec_path = agent_yaml_path.parent / cts_plan.RUN_RECORD
        if not _rec_path.is_file():
            raise FileNotFoundError(f"teacher-student checkpoint {checkpoint_path} has no {cts_plan.RUN_RECORD} beside "
                                    f"agent.yaml; the student's head columns cannot be recovered from the weights")
        cts_record = json.loads(_rec_path.read_text(encoding="utf-8"))
    elif _family != "amp" and any(k.startswith("cnns.") for k in _state):
        _rec_path = agent_yaml_path.parent / CNN_RECORD
        if not _rec_path.is_file():
            raise FileNotFoundError(f"CNN actor checkpoint {checkpoint_path} has no {CNN_RECORD} beside agent.yaml; "
                                    f"its encoder strides cannot be recovered from the weights")
        record = json.loads(_rec_path.read_text(encoding="utf-8"))
    try:
        module, _normalizer, layout = load_actor(ckpt, activation=activation, cnn_record=record, cts_record=cts_record)
    except ValueError as exc:
        raise ValueError(f"{checkpoint_path} {exc}") from exc
    # The run's observation normalizer goes in front of the graph as constants (consumers feed raw observations).
    module = fold_actor_normalizer(module, ckpt, agent)
    normalizer_proof = export_normalizer_proof(ckpt, agent, module)

    if cts_record is not None:
        meta = {k: layout[k] for k in ("obs_dim", "action_dim", "hidden_dims", "activation", "image_inputs")}
        names = ["obs"] + [i["name"] for i in meta["image_inputs"]]
        dummies = (torch.zeros(1, meta["obs_dim"]),) + tuple(torch.zeros(1, *i["shape"]) for i in meta["image_inputs"])
        export_self_contained(module, dummies, onnx_out_path, input_names=names, output_names=["action"],
                              dynamic_axes={**{n: {0: "batch"} for n in names}, "action": {0: "batch"}},
                              opset_version=18 if meta["image_inputs"] else 17, do_constant_folding=True)
        log.info("Exported the teacher-student run's student -> ONNX: %s (obs=%d images=%s action=%d)",
                 onnx_out_path, meta["obs_dim"], [i["shape"] for i in meta["image_inputs"]], meta["action_dim"])
        if not meta["image_inputs"]:
            meta.pop("image_inputs")
        return {**normalizer_proof, **meta, "cts": "student"}

    if record is not None:
        meta = {k: layout[k] for k in ("obs_dim", "action_dim", "hidden_dims", "activation", "image_inputs")}
        names = ["obs"] + [i["name"] for i in meta["image_inputs"]]
        dummies = (torch.zeros(1, meta["obs_dim"]),) + tuple(torch.zeros(1, *i["shape"]) for i in meta["image_inputs"])
        export_self_contained(module, dummies, onnx_out_path, input_names=names, output_names=["action"],
                              dynamic_axes={**{n: {0: "batch"} for n in names}, "action": {0: "batch"}},
                              opset_version=18, do_constant_folding=True)  # ReduceMax takes axes as an input from 18
        log.info("Exported rsl_rl CNN actor -> ONNX: %s (obs=%d images=%s action=%d)", onnx_out_path,
                 meta["obs_dim"], [i["shape"] for i in meta["image_inputs"]], meta["action_dim"])
        return {**normalizer_proof, **meta}

    # ── 3. Recurrent (GRU/LSTM) actor → export with hidden-state ports ─
    if layout["recurrent"] is not None:
        rec = layout["recurrent"]
        spec = {"input_size": layout["obs_dim"], "rnn_type": rec["rnn_type"],
                "hidden_size": rec["hidden_size"], "num_layers": rec["num_layers"]}
        inputs, in_names, out_names, axes = _recurrent_export_io(spec)
        export_self_contained(
            module, inputs, onnx_out_path,
            input_names=in_names, output_names=out_names,
            dynamic_axes=axes, opset_version=17, do_constant_folding=True,
        )
        log.info(
            "Exported recurrent %s actor → ONNX: %s (obs=%d action=%d "
            "rnn=%s hidden=%d layers=%d head=%s activation=%s)",
            layout["format"], onnx_out_path, layout["obs_dim"], layout["action_dim"],
            rec["rnn_type"], rec["hidden_size"], rec["num_layers"],
            layout["hidden_dims"], activation,
        )
        return {
            **normalizer_proof,
            "obs_dim": layout["obs_dim"],
            "action_dim": layout["action_dim"],
            "hidden_dims": layout["hidden_dims"],
            "activation": activation,
            "recurrent": dict(rec),
        }

    # ── 3b. Feed-forward MLP actor (default) ──────────────────────────
    obs_dim, hidden_dims, action_dim = layout["obs_dim"], layout["hidden_dims"], layout["action_dim"]
    log.info(
        "Detected %s actor: obs=%d hidden=%s action=%d activation=%s",
        layout["format"], obs_dim, hidden_dims, action_dim, activation,
    )

    # ── 5. Export to ONNX ─────────────────────────────────────────────
    dummy = torch.zeros(1, obs_dim, dtype=torch.float32)
    export_self_contained(
        module,
        dummy,
        onnx_out_path,
        input_names=["obs"],
        output_names=["action"],
        dynamic_axes={"obs": {0: "batch"}, "action": {0: "batch"}},
        opset_version=17,
        do_constant_folding=True,
    )

    log.info(
        "Exported rsl_rl actor → ONNX: %s (obs=%d action=%d hidden=%s activation=%s)",
        onnx_out_path,
        obs_dim,
        action_dim,
        hidden_dims,
        activation,
    )

    return {
        **normalizer_proof,
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "hidden_dims": hidden_dims,
        "activation": activation,
    }


def export_rsl_rl_actor_to_torchscript(
    checkpoint_path: Path,
    agent_yaml_path: Path,
    ts_out_path: Path,
) -> Dict[str, Any]:
    """Convert an rsl_rl actor checkpoint to ``policy.pt`` (TorchScript).

    Companion to :func:`export_rsl_rl_actor_to_onnx`; reuses the same MLP
    rebuild path. Produced when the Export node's ``include_torchscript``
    is True so a bundle can ship both formats — deploy stacks that prefer
    ``torch.jit.load`` (no onnxruntime dependency) get a native option.
    """
    checkpoint_path = Path(checkpoint_path)
    agent_yaml_path = Path(agent_yaml_path)
    ts_out_path = Path(ts_out_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint_path}")

    activation = "elu"
    agent = None
    if agent_yaml_path.is_file():
        import yaml
        try:
            from application.training.isaac_lab.manifest_parser import _IsaacLabEnvYamlLoader
            with agent_yaml_path.open("r", encoding="utf-8") as fh:
                agent = yaml.load(fh, Loader=_IsaacLabEnvYamlLoader)
        except Exception:
            with agent_yaml_path.open("r", encoding="utf-8") as fh:
                agent = yaml.safe_load(fh)
        if isinstance(agent, dict):
            actor_cfg = agent.get("actor") or {}
            activation = str(actor_cfg.get("activation") or "elu")

    import torch
    from application.training.policy_checkpoint import fold_actor_normalizer, load_actor

    # WHY KEPT: same provenance as the ONNX-export branch above — checkpoint_path
    # is a fresh trainer artifact under PROJECTS_DIR. Plan P1-1.
    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    module, _normalizer, layout = load_actor(ckpt, activation=activation)
    module = fold_actor_normalizer(module, ckpt, agent if isinstance(agent, dict) else None)

    # Recurrent (GRU/LSTM) actor → trace with hidden-state inputs (缺口①).
    if layout["recurrent"] is not None:
        rec = layout["recurrent"]
        spec = {"input_size": layout["obs_dim"], "rnn_type": rec["rnn_type"],
                "hidden_size": rec["hidden_size"], "num_layers": rec["num_layers"]}
        inputs, _in, _out, _ax = _recurrent_export_io(spec)
        ts_out_path.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            scripted = torch.jit.trace(module, inputs)
        scripted.save(str(ts_out_path))
        log.info(
            "Exported recurrent rsl_rl actor → TorchScript: %s (rnn=%s hidden=%d layers=%d)",
            ts_out_path, rec["rnn_type"], rec["hidden_size"], rec["num_layers"],
        )
        return {
            "obs_dim": layout["obs_dim"],
            "action_dim": layout["action_dim"],
            "hidden_dims": layout["hidden_dims"],
            "activation": activation,
            "recurrent": dict(rec),
        }

    obs_dim, hidden_dims, action_dim = layout["obs_dim"], layout["hidden_dims"], layout["action_dim"]

    ts_out_path.parent.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, obs_dim, dtype=torch.float32)
    with torch.no_grad():
        scripted = torch.jit.trace(module, dummy)
    scripted.save(str(ts_out_path))

    log.info(
        "Exported rsl_rl actor → TorchScript: %s (obs=%d action=%d hidden=%s activation=%s)",
        ts_out_path, obs_dim, action_dim, hidden_dims, activation,
    )
    return {
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "hidden_dims": hidden_dims,
        "activation": activation,
    }
