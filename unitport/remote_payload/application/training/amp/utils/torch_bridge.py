"""Explicit Torch boundaries for AMP, without changing the simulator backend."""
from __future__ import annotations


def torch_device(device):
    """Resolve Torch/string/Warp device names for Torch consumers only."""
    import torch

    if isinstance(device, torch.device):
        return device
    if isinstance(device, str):
        return torch.device(device)
    import warp

    # Warp checks CUDA context/UVA compatibility; str(device) cannot do that.
    return torch.device(warp.device_to_torch(device))


def as_torch(value):
    """Return a Torch view of an existing tensor using the DLPack protocol.

    Warp arrays implement DLPack. Keeping this conversion at the AMP boundary
    preserves device placement and shared storage without copying through CPU.
    Unsupported objects fail explicitly instead of silently selecting a backend.
    """
    import torch

    if isinstance(value, torch.Tensor):
        return value
    # Isaac Lab TensorAPI ProxyArray exposes its cached Torch view explicitly.
    view = getattr(value, "torch", None)
    if view is not None:
        if not isinstance(view, torch.Tensor):
            raise TypeError("AMP TensorAPI .torch view is not a Torch tensor")
        return view
    if hasattr(value, "__dlpack__"):
        return torch.from_dlpack(value)
    raise TypeError(f"AMP requires a Torch tensor or DLPack array, got {type(value).__name__}")


def normalize_obs(value):
    """Coerce whatever the env returned into a plain ``torch.Tensor``.

    The vendored AMP runner expects ``actor_critic.act(obs)`` to receive
    a vanilla ``torch.Tensor`` of shape ``(num_envs, num_obs)``. Modern
    Isaac Lab + RslRlVecEnvWrapper can return any of:

      - ``torch.Tensor``                  (the happy path)
      - ``(tensor, extras_dict)``         (rsl_rl 2.x ``get_observations``)
      - ``dict[str, torch.Tensor]``       (un-concatenated ObsGroup)
      - ``TensorDict`` / similar wrapper  (some Isaac Lab releases)
      - any of the above wrapped in another tuple

    All of these break ``nn.Linear``'s ``__torch_function__`` dispatch
    with the cryptic ``Multiple dispatch failed for 'torch.nn.linear'``
    when fed straight in. This helper unwraps recursively, sorts the
    dict's keys for determinism, concatenates along the feature dim,
    and finally casts to a plain ``torch.Tensor`` (no subclass) so
    every downstream op gets the standard dispatch.

    The result is also ``.clone().contiguous()``-ed to detach from any
    underlying obs-manager buffer that might get reused / cleared on the
    next env operation. We've seen Isaac Lab's obs manager hand back
    tensor *views* into buffers that get rezeroed when the env steps,
    which manifested as ``obs`` having shape ``(N, 48)`` at the start
    of ``learn()`` and ``(N, 0)`` at the first ``act()`` call.
    """
    import torch

    if value is None:
        return None
    # tuple → first element (rsl_rl 2.x get_observations() returns
    # ``(obs_tensor, extras_dict)``). A `while`, not an `if`: the docstring
    # above has always promised "any of the above wrapped in another tuple"
    # and said "unwraps recursively", while the code peeled exactly one layer
    # -- measured 2026-09-13, `((tensor, extras),)` came out as
    # "Could not infer dtype of dict". Each pass strictly descends, so this
    # terminates.
    while isinstance(value, tuple) and value:
        value = value[0]
    # TensorDict / TensorDictBase / any dict-like with keys() + __getitem__
    # that is NOT a Python dict subclass. Isaac Lab 2.x's ObsManager hands
    # back the obs wrapped in a TensorDict whose ``batch_size`` is (num_envs,)
    # and which exposes the actual (num_envs, num_obs) tensor under the
    # ``"policy"`` key. Plain ``torch.as_tensor`` on a TensorDict fails with
    # "Multiple dispatch failed for 'torch.nn.linear'" because the subclass
    # overrides ``__torch_function__`` and short-circuits all nn ops.
    if not isinstance(value, dict) and not isinstance(value, torch.Tensor):
        if hasattr(value, "keys") and hasattr(value, "__getitem__"):
            try:
                _keys = list(value.keys())
                if _keys:
                    if "policy" in _keys:
                        value = value["policy"]
                    else:
                        value = value[_keys[0]]
            except Exception:
                pass
    # dict / dict-like → concat sorted keys along feature dim
    if isinstance(value, dict):
        keys = sorted(value.keys())
        value = torch.cat([value[k] for k in keys], dim=-1)
    # Force a plain torch.Tensor — drops any subclass that might have
    # an obstructive __torch_function__.
    if not isinstance(value, torch.Tensor):
        value = torch.as_tensor(value)
    elif type(value) is not torch.Tensor:
        # ``isinstance`` is True for subclasses; ``type`` checks the
        # exact class. Subclasses (e.g. TensorDict / wrapped) get
        # rebuilt as plain Tensors via ``.as_subclass``.
        value = value.as_subclass(torch.Tensor)
    # Defensive copy — see docstring above for the buffer-reuse footgun.
    return value.clone().contiguous()
