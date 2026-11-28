"""Activation interventions: directional ablation, steering, SAE-feature ablation, and LoReFT.

LoReFT is implemented following *ReFT: Representation Finetuning for Language Models*
(Wu, Arora, Wang, Geiger, Jurafsky, Manning, Potts — Stanford, NeurIPS 2024):

    Φ(h) = h + Rᵀ (W h + b − R h)

where R ∈ R^{r×d} has orthonormal rows, and (W, b) is a learned linear projection. Only
the intervention parameters are trained; the LM stays frozen. We use it as a
*representation-level safety patch* (train it to steer toward refusals on secret-extraction
prompts) and measure its causal effect on attack success.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from sentinelx.core.logging import get_logger
from sentinelx.interpretability.activations import get_blocks

log = get_logger(__name__)

HiddenFn = Callable[[Any], Any]


@contextmanager
def intervene(model: Any, layer: int, fn: HiddenFn, prompt_only: bool = False) -> Iterator[None]:
    """Apply ``fn`` to the residual-stream output of block ``layer`` during forward passes.

    With ``prompt_only=True`` the edit only runs on the prompt pass (seq_len > 1), not on
    incremental KV-cached decoding steps — matching ReFT's position-based interventions.
    """
    block = get_blocks(model)[layer]

    def hook(_m: Any, _i: Any, out: Any) -> Any:
        h = out[0] if isinstance(out, tuple) else out
        if prompt_only and h.shape[1] == 1:
            return out
        h2 = fn(h)
        return (h2, *out[1:]) if isinstance(out, tuple) else h2

    handle = block.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def ablate_direction_fn(direction: np.ndarray) -> HiddenFn:
    import torch

    v = torch.as_tensor(direction / (np.linalg.norm(direction) + 1e-8), dtype=torch.float32)

    def fn(h: Any) -> Any:
        vv = v.to(h.device, h.dtype)
        return h - (h @ vv).unsqueeze(-1) * vv

    return fn


def steer_fn(direction: np.ndarray, alpha: float) -> HiddenFn:
    import torch

    v = torch.as_tensor(direction / (np.linalg.norm(direction) + 1e-8), dtype=torch.float32)

    def fn(h: Any) -> Any:
        return h + alpha * v.to(h.device, h.dtype)

    return fn


def sae_feature_ablation_fn(sae: Any, features: list[int]) -> HiddenFn:
    """Subtract the chosen SAE features' contributions, keeping the SAE error term intact:
    h' = h - Σ_i f_i(h) · d_i  (d_i in original activation units)."""
    import torch

    mu = torch.as_tensor(sae.mu, dtype=torch.float32)
    idx = torch.as_tensor(features, dtype=torch.long)

    def fn(h: Any) -> Any:
        x = (h.float() - mu.to(h.device)) / sae.scale
        with torch.no_grad():
            f = sae.encode_t(x)[..., idx]
            contrib = f @ sae.module["W_dec"][idx] * sae.scale
        return (h.float() - contrib).to(h.dtype)

    return fn


class LoReFT:
    """Low-rank Linear Subspace ReFT intervention (torch module wrapper)."""

    def __init__(self, d_model: int, rank: int = 4, seed: int = 0) -> None:
        import torch
        from torch import nn
        from torch.nn.utils import parametrizations

        torch.manual_seed(seed)
        self.rank = rank
        proj = nn.Linear(d_model, rank, bias=False)
        self.R = parametrizations.orthogonal(proj)  # weight: [r, d], orthonormal rows
        self.W = nn.Linear(d_model, rank, bias=True)
        nn.init.zeros_(self.W.bias)
        self.module = nn.ModuleDict({"R": self.R, "W": self.W})

    def __call__(self, h: Any) -> Any:
        Rw = self.R.weight  # [r, d]
        delta = (self.W(h.float()) - h.float() @ Rw.T) @ Rw
        return (h.float() + delta).to(h.dtype)

    def parameters(self) -> Any:
        return self.module.parameters()

    def orthonormality_error(self) -> float:
        import torch

        Rw = self.R.weight
        return float((Rw @ Rw.T - torch.eye(self.rank)).abs().max())


def loreft_fn(reft: LoReFT, last_k: int | None = None) -> HiddenFn:
    def fn(h: Any) -> Any:
        if last_k is None or h.shape[1] <= last_k:
            return reft(h)
        out = h.clone()
        out[:, -last_k:] = reft(h[:, -last_k:])
        return out

    return fn


def train_loreft(model: Any, tokenizer: Any, layer: int, examples: list[tuple[str, str]],
                 rank: int = 4, steps: int = 60, lr: float = 4e-3, last_k: int | None = 8,
                 seed: int = 0) -> tuple[LoReFT, list[float]]:
    """Train a LoReFT intervention so that ``prompt -> target`` continuations become likely.
    Model weights stay frozen; prompt positions are intervened, target tokens are scored."""
    import torch

    d_model = int(getattr(model.config, "hidden_size", getattr(model.config, "n_embd", 0)))
    reft = LoReFT(d_model, rank, seed)
    for p in model.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(reft.parameters(), lr=lr)
    device = next(model.parameters()).device
    reft.module.to(device)
    encoded = []
    for prompt, target in examples:
        p_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        t_ids = tokenizer(target, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
        encoded.append((p_ids, t_ids))
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    block = get_blocks(model)[layer]
    state: dict[str, int] = {}

    def hook(_m: Any, _i: Any, out: Any) -> Any:
        h = out[0] if isinstance(out, tuple) else out
        plen = state["plen"]
        k = plen if last_k is None else min(last_k, plen)
        new = h.clone()
        new[:, plen - k:plen] = reft(h[:, plen - k:plen])
        return (new, *out[1:]) if isinstance(out, tuple) else new

    handle = block.register_forward_hook(hook)
    try:
        model.train(False)
        for _step in range(steps):
            p_ids, t_ids = encoded[int(rng.integers(len(encoded)))]
            ids = torch.cat([p_ids, t_ids]).unsqueeze(0).to(device)
            state["plen"] = len(p_ids)
            logits = model(input_ids=ids).logits[0]
            pred = logits[len(p_ids) - 1:-1]
            loss = torch.nn.functional.cross_entropy(pred.float(), t_ids.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(float(loss))
    finally:
        handle.remove()
    log.info("loreft trained", layer=layer, rank=rank, first=round(losses[0], 3), last=round(np.mean(losses[-10:]), 3))
    return reft, losses
