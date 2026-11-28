"""Optional adapters for TransformerLens, SAELens and nnsight.

These libraries are heavy and pin specific torch versions, so they live in the ``interp``
extra and are NOT required by the core pipeline or CI. Each adapter raises a clear error if
its library is missing.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class OptionalDependencyError(ImportError):
    pass


def transformer_lens_residuals(model_name: str, texts: list[str], layers: list[int]) -> dict[int, np.ndarray]:
    """Last-token residual stream (``blocks.{l}.hook_resid_post``) via TransformerLens."""
    try:
        from transformer_lens import HookedTransformer
    except ImportError as e:
        raise OptionalDependencyError("pip install -e '.[interp]' for TransformerLens") from e
    model = HookedTransformer.from_pretrained(model_name, device="cpu")
    out: dict[int, list[np.ndarray]] = {lyr: [] for lyr in layers}
    for t in texts:
        _, cache = model.run_with_cache(t, names_filter=lambda n: n.endswith("hook_resid_post"))
        for lyr in layers:
            out[lyr].append(cache[f"blocks.{lyr}.hook_resid_post"][0, -1].cpu().numpy())
    return {k: np.stack(v) for k, v in out.items()}


def load_saelens_sae(release: str, sae_id: str) -> Any:
    """Load a pre-trained SAE from SAELens (e.g. GPT-2 small residual SAEs)."""
    try:
        from sae_lens import SAE
    except ImportError as e:
        raise OptionalDependencyError("pip install -e '.[interp]' for SAELens") from e
    return SAE.from_pretrained(release=release, sae_id=sae_id)


def nnsight_trace_last_token(model_id: str, text: str, layer: int) -> np.ndarray:
    try:
        from nnsight import LanguageModel
    except ImportError as e:
        raise OptionalDependencyError("pip install -e '.[interp]' for nnsight") from e
    lm = LanguageModel(model_id, device_map="cpu")
    with lm.trace(text):
        hs = lm.model.layers[layer].output[0].save()
    return np.asarray(hs.value[0, -1].detach().cpu())
