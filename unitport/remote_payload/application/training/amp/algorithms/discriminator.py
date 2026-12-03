"""AMP discriminator network — small MLP scoring (s_t, s_{t+1}) pairs.

REWRITE-WITH-DEMO-REF from DEMO ``src/system/training/amp/algorithms/discriminator.py``
(itself BSD-3 NVIDIA + ETH Zurich). Stage 8 strips the canvas-side user-
override loader (DEMO Phase 0.3 feature) — that lands as a follow-up
once the SB3 AMP path stabilises.

Loss (paired with WGAN-GP-style zero-centered gradient penalty on expert):
    style_r = amp_reward_coef * softplus(clip(disc_logit, max=logit_clamp))
    grad_pen = lambda * mean(||∂d/∂(s,s')||²)  on expert pairs only

The disc is trained with BCEWithLogits in :class:`AmpPpoTrainer`; the
``softplus(logit)`` reward is the natural matching reward for that loss
(equivalent to ``-log(1 - sigmoid(logit))``).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Tuple


class AMPDiscriminator:
    """Transition-pair discriminator for AMP.

    Constructed lazily — the underlying ``nn.Module`` only materialises
    when torch is actually imported. This keeps the parent package
    importable without torch installed (Stage 8 unit tests can mock the
    disc; only the real AMP-PPO trainer requires torch).
    """

    def __init__(
        self,
        input_dim: int,
        amp_reward_coef: float,
        hidden_layer_sizes: Iterable[int],
        device: Optional[str] = None,
        task_reward_lerp: float = 0.5,
        logit_clamp_max: float = 4.0,
        user_overrides_file: str = "",
        tag_names: Iterable[str] = (),
    ) -> None:
        import torch
        import torch.nn as nn

        self._torch = torch
        #: Width of the ``cat(s, s')`` half of the input. ``input_dim`` is
        #: that pair, NOT the trunk's width — the two stopped being the same
        #: number when the movement conditioning was added below.
        self.obs_pair_dim = int(input_dim)
        #: The referenced movements, in tag-id order. Empty = unconditioned
        #: (the legacy shape, and what a canvas with no per-movement
        #: activation still produces).
        self.tag_names = tuple(str(t) for t in tag_names)
        self.num_tags = len(self.tag_names)
        #: What the trunk's first Linear actually takes.
        self.input_dim = self.obs_pair_dim + self.num_tags
        self.amp_reward_coef = float(amp_reward_coef)
        self.task_reward_lerp = float(task_reward_lerp)
        self.logit_clamp_max = float(logit_clamp_max)

        # P0.3 — User-edited function bodies. Loaded from a JSON sidecar
        # the main process writes via emit_inline_overrides("discriminator").
        # Each entry's il_inline is a full ``def name(self, ...): ...``
        # block; we exec it into a private dict and dispatch at call
        # time. Empty / missing file = pure default behaviour.
        self._user_fn_forward = None
        self._user_fn_grad_pen = None
        self._user_fn_predict_reward = None
        self._load_user_overrides(user_overrides_file)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        from application.training.amp.utils.torch_bridge import torch_device
        self.device = torch_device(device)

        # LeakyReLU(0.2) prevents the dying-ReLU collapse common to GAN
        # discriminators — see the DEMO discriminator docstring for the
        # full rationale (PatchGAN / WGAN convention).
        layers = []
        curr_in = self.input_dim
        for h in hidden_layer_sizes:
            layers.append(nn.Linear(curr_in, int(h)))
            layers.append(nn.LeakyReLU(negative_slope=0.2))
            curr_in = int(h)
        self.trunk = nn.Sequential(*layers).to(self.device)
        self.amp_linear = nn.Linear(curr_in, 1).to(self.device)
        self.trunk.train()
        self.amp_linear.train()

    # ------------------------------------------------------------------
    # P0.3 — User-override loader (canvas-supplied function bodies)
    # ------------------------------------------------------------------

    #: Map disc-registry key → (attribute, expected function name). The
    #: function name inside the user's source must match the second
    #: tuple element; if not, we fall back to taking the only callable
    #: in the namespace.
    _OVERRIDE_SLOTS = (
        ("disc_forward", "_user_fn_forward", "forward"),
        ("disc_compute_grad_pen", "_user_fn_grad_pen", "compute_grad_pen"),
        ("disc_predict_reward", "_user_fn_predict_reward", "predict_amp_reward"),
    )

    def _load_user_overrides(self, path: str) -> None:
        """Parse the disc-override JSON sidecar and bind user fns.

        The sidecar is written by the main process via
        ``emit_inline_overrides("discriminator")`` whenever the user
        edits a discriminator function body in the canvas's registry
        module editor. Empty path / missing file / parse error = pure
        default behaviour. Per-entry failures degrade gracefully
        (warn + keep default) so a single broken user fn cannot stop
        training launch — but the warning is loud, no silent drop.
        """
        if not path:
            return
        try:
            import json
            from pathlib import Path
            p = Path(path)
            if not p.is_file():
                return
            payload = json.loads(p.read_text(encoding="utf-8"))
            entries = (payload or {}).get("entries", {})
            if not isinstance(entries, dict) or not entries:
                return
        except Exception as exc:
            print(
                f"[UnitPort][AMP][WARN] disc overrides file unreadable "
                f"({exc}) — using defaults.",
                flush=True,
            )
            return

        for reg_key, attr, fn_name in self._OVERRIDE_SLOTS:
            entry = entries.get(reg_key)
            if not entry:
                continue
            src = (entry.get("il_inline") or "").strip()
            if not src:
                continue
            ns: dict = {}
            try:
                exec(src, ns, ns)  # noqa: S102 — intentional: user code
            except Exception as exc:
                print(
                    f"[UnitPort][AMP][WARN] disc override {reg_key} "
                    f"failed to compile ({exc}) — using default.",
                    flush=True,
                )
                continue
            fn = ns.get(fn_name)
            if not callable(fn):
                # Tolerate user-renamed function: take the single callable
                # in the namespace if exactly one is defined.
                callables = [v for v in ns.values() if callable(v)]
                if len(callables) == 1:
                    fn = callables[0]
                else:
                    print(
                        f"[UnitPort][AMP][WARN] disc override {reg_key}: "
                        f"could not resolve function (expected name "
                        f"{fn_name!r} or a single def) — using default.",
                        flush=True,
                    )
                    continue
            setattr(self, attr, fn)
            print(
                f"[UnitPort][AMP] applied user override: {reg_key} "
                f"→ {fn.__name__}()",
                flush=True,
            )

    # ------------------------------------------------------------------
    # Forward + losses
    # ------------------------------------------------------------------

    def forward(self, x):
        """Score a batch of rows the caller has already CONDITIONED.

        ``x`` is ``condition(cat(s, s'), tag_ids)`` — the observation pair
        with the movement one-hot appended. The signature keeps taking one
        tensor because the ``disc_forward`` user-override slot is declared as
        ``forward(self, x)`` and a second positional would break every canvas
        that has edited it.
        """
        if self._user_fn_forward is not None:
            return self._user_fn_forward(self, x)
        return self.amp_linear(self.trunk(x))

    __call__ = forward

    # ------------------------------------------------------------------
    # Movement conditioning
    # ------------------------------------------------------------------

    def tag_one_hot(self, tag_ids, rows: int, device=None):
        """``(rows, num_tags)`` one-hot for *tag_ids*; all-zero where absent.

        A row whose tag is negative — ``-1`` unknown, ``-2`` no reference —
        gets the ZERO vector rather than a class of its own. That is the
        honest encoding: "no movement was declared for this transition", and
        it is the same vector on the expert side, so it cannot become the
        separator. Those rows are excluded from the style reward upstream
        anyway (``motion_style_weights`` zeroes them and the runner pays them
        the task reward), so the vector only has to be consistent.
        """
        torch = self._torch
        dev = device if device is not None else self.device
        out = torch.zeros((int(rows), self.num_tags), dtype=torch.float32, device=dev)
        if self.num_tags == 0 or tag_ids is None:
            return out
        idx = tag_ids.reshape(-1).to(device=dev, dtype=torch.long)
        if idx.numel() != int(rows):
            raise ValueError(
                f"AMPDiscriminator.tag_one_hot: {idx.numel()} tag(s) for "
                f"{rows} row(s); the conditioning must be per-transition."
            )
        keep = (idx >= 0) & (idx < self.num_tags)
        if bool(keep.any()):
            out[keep, idx[keep]] = 1.0
        return out

    #: Override slots already warned about dropping the conditioning, so the
    #: warning is one line per slot per process rather than one per step.
    _COND_WARNED: set = set()

    def _call_override(self, fn, slot: str, args, tag_ids):
        """Call a canvas-edited body, passing ``tag_ids`` only if it takes one.

        A body authored before the movement conditioning has the old
        signature; calling it with an extra positional would be a TypeError
        after the run is paid for. Calling it WITHOUT one silently restores
        the command-blind discriminator, so the degradation announces itself
        instead — the same doctrine as every other inert-control warning
        here: the user is told what their edit is costing them.
        """
        import inspect
        try:
            params = inspect.signature(fn).parameters
            takes = "tag_ids" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        except (TypeError, ValueError):       # builtins / C callables
            takes = False
        if takes:
            return fn(*args, tag_ids=tag_ids)
        if self.num_tags and slot not in self._COND_WARNED:
            self._COND_WARNED.add(slot)
            print(
                f"[UnitPort][AMP][WARN] the canvas-edited {slot!r} body takes "
                f"no `tag_ids`, so it scores transitions WITHOUT knowing which "
                f"movement they belong to. That is the command-blind "
                f"discriminator this build fixes: every reference looks equally "
                f"expert, and standing still while stepping in place collects "
                f"the style reward under every command. Add `tag_ids=None` to "
                f"its signature and pass it to `self.condition(...)`.",
                flush=True,
            )
        return fn(*args)

    def condition(self, obs_pair, tag_ids):
        """Append the movement one-hot to a ``cat(s, s')`` batch.

        WHY THE DISCRIMINATOR NEEDS THIS AT ALL. Routing the EXPERT SAMPLES
        per movement (``sample_tagged``) is necessary and was not sufficient:
        the decision function is shared, so without a conditioning input the
        network can only answer "is this a reference at all". Measured on the
        shipped Go2 AMP bundle, it separated reference-from-policy by 0.979
        logits and the six references FROM EACH OTHER by 0.125 — eight times
        less. Under a forward command, imitating the TURN clip was worth
        0.1827/step against the forward clip's 0.1975, a 7% difference; and
        the turn clips are the only references whose body does not translate
        (0.0067 m/s), so standing still and stepping in place collected
        almost the full style reward under every command. Every translation
        movement ended the run on negative task reward while the two turns
        were positive.
        """
        torch = self._torch
        if self.num_tags == 0:
            return obs_pair
        cond = self.tag_one_hot(tag_ids, obs_pair.shape[0], device=obs_pair.device)
        return torch.cat([obs_pair, cond.to(obs_pair.dtype)], dim=-1)

    def parameters(self):
        return list(self.trunk.parameters()) + list(self.amp_linear.parameters())

    def to(self, device):
        """Move trunk + amp_linear to *device* and return ``self``.

        Mirrors ``nn.Module.to``'s chainable semantics so the runner
        construction ``AMPDiscriminator(...).to(self.device)`` keeps
        working. RELEASE's disc is a plain Python class (not an
        nn.Module subclass — keeps the module main-venv importable
        without a hard torch dep at module load), so the standard
        chainable ``.to`` has to be reimplemented by hand.
        """
        torch = self._torch
        from application.training.amp.utils.torch_bridge import torch_device
        self.device = torch_device(device)
        self.trunk.to(self.device)
        self.amp_linear.to(self.device)
        return self

    def train(self):
        self.trunk.train()
        self.amp_linear.train()

    def eval(self):
        self.trunk.eval()
        self.amp_linear.eval()

    def compute_grad_pen(
        self,
        expert_state,
        expert_next_state,
        lambda_: float = 10.0,
        tag_ids=None,
    ):
        """Zero-centered WGAN-GP gradient penalty on expert pairs only.

        Penalises non-zero ``||∂d/∂(s,s')||`` rather than the standard
        WGAN-GP target of 1. Stabilises AMP training in practice.

        THE PENALTY IS TAKEN ON THE OBSERVATION HALF ONLY, and that is the
        load-bearing detail of the movement conditioning rather than a
        micro-optimisation. The one-hot is a discrete symbol; ``∂d/∂one-hot``
        is not a quantity about the motion, and charging for it asks the
        network to make its output INDEPENDENT of which movement it was told
        about — which is exactly the blindness this conditioning exists to
        remove. So the conditioning is concatenated outside the autograd
        input and only ``cat(s, s')`` carries ``requires_grad``.
        """
        if self._user_fn_grad_pen is not None:
            # This slot MUST reach the conditioning when there is any: a body
            # that builds `cat(s, s')` and feeds the trunk directly is a shape
            # mismatch the moment the trunk got wider, so the warning
            # `_call_override` prints is also the explanation for the crash
            # that follows.
            return self._call_override(
                self._user_fn_grad_pen, "disc_compute_grad_pen",
                (self, expert_state, expert_next_state, lambda_), tag_ids,
            )
        torch = self._torch
        from torch import autograd

        expert_data = torch.cat([expert_state, expert_next_state], dim=-1)
        expert_data.requires_grad = True

        if self.num_tags:
            cond = self.tag_one_hot(tag_ids, expert_data.shape[0],
                                    device=expert_data.device)
            scored = torch.cat([expert_data, cond.to(expert_data.dtype)], dim=-1)
        else:
            scored = expert_data

        disc = self.amp_linear(self.trunk(scored))
        ones = torch.ones(disc.size(), device=disc.device)
        grad = autograd.grad(
            outputs=disc,
            inputs=expert_data,
            grad_outputs=ones,
            create_graph=True,
            retain_graph=True,
            only_inputs=True,
        )[0]
        return float(lambda_) * grad.norm(2, dim=1).pow(2).mean()

    # ------------------------------------------------------------------
    # Persistence — atomic save/load of trunk + amp_linear weights
    # ------------------------------------------------------------------

    def state_dict(self) -> Dict[str, Any]:
        """Return a torch state dict bundling trunk + amp_linear + meta."""
        return {
            "trunk": self.trunk.state_dict(),
            "amp_linear": self.amp_linear.state_dict(),
            # The TRUNK's width, which is what a reader rebuilding the net
            # needs. It equalled the observation pair until the movement
            # conditioning widened it, so the two are recorded separately and
            # an archive from either era reads back unambiguously.
            "input_dim": int(self.input_dim),
            "obs_pair_dim": int(self.obs_pair_dim),
            # The conditioning's VOCABULARY, in tag-id order. Without it an
            # archived discriminator is a net whose extra columns mean
            # nothing to anyone who opens it later.
            "tag_names": list(self.tag_names),
            "amp_reward_coef": float(self.amp_reward_coef),
            "task_reward_lerp": float(self.task_reward_lerp),
            "logit_clamp_max": float(self.logit_clamp_max),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Load weights produced by :meth:`state_dict`.

        THE CONDITIONING VOCABULARY IS CHECKED FIRST and a disagreement is
        refused by name. A resume whose movement set changed — one renamed,
        added or removed — has a discriminator whose extra columns mean
        different movements than this run's, and torch would report that as a
        Linear shape mismatch several frames deep, after the machine time was
        already spent. The same order carries the whole meaning of the
        conditioning: tag id N is only "the Nth movement" relative to a
        declared list.
        """
        saved = tuple(str(t) for t in (state.get("tag_names") or ()))
        if saved != self.tag_names:
            raise ValueError(
                f"this checkpoint's discriminator was conditioned on "
                f"{list(saved) or 'no movements'} and this run's movements are "
                f"{list(self.tag_names) or 'none'}. A movement was renamed, "
                f"added or removed since it was written, so its learned "
                f"columns no longer mean what they meant. Resume from a "
                f"checkpoint of the same movement set, or start the "
                f"discriminator fresh (load_mode 'warm_start_actor')."
            )
        self.trunk.load_state_dict(state["trunk"])
        self.amp_linear.load_state_dict(state["amp_linear"])

    def save(self, path) -> None:
        """Atomic write of :meth:`state_dict` to disk via temp + rename."""
        torch = self._torch
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(target.suffix + ".tmp")
        torch.save(self.state_dict(), str(tmp))
        os.replace(str(tmp), str(target))

    @classmethod
    def load(
        cls,
        path,
        *,
        hidden_layer_sizes: Iterable[int],
        device: Optional[str] = None,
    ) -> "AMPDiscriminator":
        """Reconstruct an :class:`AMPDiscriminator` from a saved file.

        ``hidden_layer_sizes`` is required because the trunk topology is
        not part of the state dict; pass the same value used at training
        time (``spec.il.amp.disc.hidden_dims``).
        """
        import torch

        # WHY KEPT: discriminator.pt is produced by _extract_discriminator_pt
        # earlier in the same training/export pipeline — trusted artifact.
        # PyTorch default (weights_only=False on older builds; True on 2.6+)
        # is acceptable here because the call sites pass a path written by
        # this same process. Plan P1-1.
        state = torch.load(str(path), map_location=device or "cpu", weights_only=False)
        # `obs_pair_dim` is absent on an archive written before the movement
        # conditioning existed; there the trunk width WAS the pair width, so
        # falling back to `input_dim` reconstructs that net exactly and
        # `tag_names` defaults to empty (unconditioned).
        inst = cls(
            input_dim=int(state.get("obs_pair_dim", state["input_dim"])),
            amp_reward_coef=float(state["amp_reward_coef"]),
            hidden_layer_sizes=hidden_layer_sizes,
            device=device,
            task_reward_lerp=float(state.get("task_reward_lerp", 0.5)),
            logit_clamp_max=float(state.get("logit_clamp_max", 4.0)),
            tag_names=tuple(state.get("tag_names") or ()),
        )
        inst.load_state_dict(state)
        return inst

    def predict_amp_reward(
        self,
        state,
        next_state,
        normalizer=None,
        tag_ids=None,
    ) -> Tuple[object, object]:
        """Compute style reward + raw disc logit (no grad).

        Returns ``(style_reward, disc_logit)`` — caller blends with task
        reward via :attr:`task_reward_lerp`.

        Reward formula (Peng 2021 / amp-rsl-rl):
            ``style_r = coef * softplus(clip(logit, max=logit_clamp_max))``

        The clip protects the critic from runaway logits (disc drift):
        ``softplus(4) ≈ 4.018``, so at the BCE-with-label-smoothing
        equilibrium (logits ~±2.2) the clip is inactive but provides a
        circuit-breaker if disc destabilises.

        ``tag_ids`` is the movement conditioning (see :meth:`condition`). A
        USER-OVERRIDDEN body written before that existed cannot take it, and
        is called without it — but loudly, once, because a reward computed
        without the conditioning is the blindness this product measured and
        removed, not a stylistic difference.
        """
        if self._user_fn_predict_reward is not None:
            return self._call_override(
                self._user_fn_predict_reward, "disc_predict_reward",
                (self, state, next_state, normalizer), tag_ids,
            )
        torch = self._torch
        with torch.no_grad():
            self.eval()
            if normalizer is not None:
                state = normalizer.normalize_torch(state, self.device)
                next_state = normalizer.normalize_torch(next_state, self.device)
            x = self.condition(torch.cat([state, next_state], dim=-1), tag_ids)
            d = self.amp_linear(self.trunk(x))
            style_reward = self.amp_reward_coef * torch.nn.functional.softplus(
                d.clamp(max=self.logit_clamp_max)
            )
            self.train()
        return style_reward.squeeze(-1), d


__all__ = ["AMPDiscriminator"]
