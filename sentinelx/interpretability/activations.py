"""Residual-stream activation extraction with PyTorch forward hooks.

Supports Llama-style (``model.layers``: SmolLM2, Qwen, Llama), GPT-2 (``transformer.h``) and
GPT-NeoX (``gpt_neox.layers``) layouts. Optional adapters for TransformerLens / nnsight are in
:mod:`sentinelx.interpretability.adapters`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np

from sentinelx.core.logging import get_logger

log = get_logger(__name__)

_BLOCK_PATHS = ("model.layers", "transformer.h", "gpt_neox.layers", "model.decoder.layers")


def _getattr_path(obj: Any, path: str) -> Any:
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def get_blocks(model: Any) -> Any:
    for path in _BLOCK_PATHS:
        try:
            blocks = _getattr_path(model, path)
        except AttributeError:
            continue
        if hasattr(blocks, "__len__"):
            return blocks
    raise ValueError(f"unsupported architecture: {type(model).__name__}")


def _hidden(output: Any) -> Any:
    return output[0] if isinstance(output, tuple) else output


Pooling = Literal["last", "mean"]


class ActivationExtractor:
    def __init__(self, model: Any, tokenizer: Any, device: str | None = None) -> None:
        import torch

        self.torch = torch
        self.model = model
        self.tokenizer = tokenizer
        self.device = device or next(model.parameters()).device
        self.blocks = get_blocks(model)
        self.n_layers = len(self.blocks)

    def resolve_layers(self, layers: list[int] | str) -> list[int]:
        if layers == "all":
            return list(range(self.n_layers))
        if isinstance(layers, str):
            raise ValueError(f"bad layers spec {layers!r}")
        return [lyr if lyr >= 0 else self.n_layers + lyr for lyr in layers]

    def extract(self, texts: list[str], layers: list[int] | str = "all", pooling: Pooling = "last",
                batch_size: int = 8, max_length: int = 384) -> dict[int, np.ndarray]:
        torch = self.torch
        layer_ids = self.resolve_layers(layers)
        store: dict[int, list[np.ndarray]] = {i: [] for i in layer_ids}
        captured: dict[int, Any] = {}

        def make_hook(i: int) -> Any:
            def hook(_mod: Any, _inp: Any, out: Any) -> None:
                captured[i] = _hidden(out).detach()
            return hook

        handles = [self.blocks[i].register_forward_hook(make_hook(i)) for i in layer_ids]
        prev_side = self.tokenizer.padding_side
        self.tokenizer.padding_side = "right"
        try:
            for start in range(0, len(texts), batch_size):
                batch = texts[start:start + batch_size]
                enc = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                                     max_length=max_length).to(self.device)
                with torch.no_grad():
                    self.model(**enc)
                mask = enc["attention_mask"]
                last_idx = mask.sum(dim=1) - 1
                for i in layer_ids:
                    h = captured[i].float()
                    if pooling == "last":
                        pooled = h[torch.arange(h.shape[0]), last_idx]
                    else:
                        m = mask.unsqueeze(-1).float()
                        pooled = (h * m).sum(1) / m.sum(1).clamp(min=1)
                    store[i].append(pooled.cpu().numpy())
        finally:
            for hd in handles:
                hd.remove()
            self.tokenizer.padding_side = prev_side
        return {i: np.concatenate(v, axis=0) for i, v in store.items()}

    def extract_tokens(self, texts: list[str], layer: int, max_length: int = 384) -> list[np.ndarray]:
        """Per-token residual activations [T_i, d] for one layer (for SAE training)."""
        torch = self.torch
        layer = self.resolve_layers([layer])[0]
        captured: dict[str, Any] = {}

        def hook(_m: Any, _i: Any, out: Any) -> None:
            captured["h"] = _hidden(out).detach()

        handle = self.blocks[layer].register_forward_hook(hook)
        out: list[np.ndarray] = []
        try:
            for t in texts:
                enc = self.tokenizer(t, return_tensors="pt", truncation=True, max_length=max_length).to(self.device)
                with torch.no_grad():
                    self.model(**enc)
                out.append(captured["h"][0].float().cpu().numpy())
        finally:
            handle.remove()
        return out

    def attention_stats(self, texts: list[str], max_length: int = 256) -> dict[str, Any]:
        """Per-layer attention entropy and attention-sink mass (attention to token 0).

        Requires the model to be loaded with ``attn_implementation='eager'``.
        """
        torch = self.torch
        ent_per_layer: list[list[float]] = []
        sink_per_layer: list[list[float]] = []
        for t in texts:
            enc = self.tokenizer(t, return_tensors="pt", truncation=True, max_length=max_length).to(self.device)
            with torch.no_grad():
                out = self.model(**enc, output_attentions=True)
            if out.attentions is None or out.attentions[0] is None:
                raise RuntimeError("model did not return attentions; load with attn_implementation='eager'")
            ents, sinks = [], []
            for a in out.attentions:  # [1, heads, q, k]
                a = a[0].float().clamp_min(1e-12)
                ents.append(float((-(a * a.log()).sum(-1)).mean()))
                sinks.append(float(a[..., 0].mean()))
            ent_per_layer.append(ents)
            sink_per_layer.append(sinks)
        return {
            "entropy_mean": np.mean(ent_per_layer, axis=0).tolist(),
            "sink_mass_mean": np.mean(sink_per_layer, axis=0).tolist(),
            "n_texts": len(texts),
        }


def save_activations(path: str | Path, acts: dict[int, np.ndarray], meta: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path.with_suffix(".npz"), **{f"layer_{k}": v for k, v in acts.items()})
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2, default=str))
    return path.with_suffix(".npz")


def load_activations(path: str | Path) -> tuple[dict[int, np.ndarray], dict[str, Any]]:
    path = Path(path)
    data = np.load(path.with_suffix(".npz"))
    acts = {int(k.split("_")[1]): data[k] for k in data.files}
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    return acts, meta
