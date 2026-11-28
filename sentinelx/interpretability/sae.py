"""A small, dependency-free Sparse Autoencoder (ReLU SAE with L1 penalty).

Follows the common recipe (Bricken et al. 2023; Cunningham et al. 2023): pre-encoder bias
subtraction, ReLU encoder, unit-norm decoder rows, and an L1 penalty weighted by decoder
norms. Pre-trained SAEs from SAELens can be used instead via the optional adapter.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from sentinelx.core.logging import get_logger

log = get_logger(__name__)


class SAEConfig(BaseModel):
    expansion: int = Field(4, ge=1, le=64)
    l1_coeff: float = Field(1.0, ge=0)
    lr: float = 1e-3
    epochs: int = 30
    batch_size: int = 128
    seed: int = 0
    normalize_inputs: bool = True


def _torch() -> Any:
    import torch

    return torch


class SparseAutoencoder:
    """Wrapper holding a torch module; numpy in/out for convenience."""

    def __init__(self, d_in: int, d_sae: int, seed: int = 0) -> None:
        torch = _torch()
        nn = torch.nn
        g = torch.Generator().manual_seed(seed)
        self.d_in, self.d_sae = d_in, d_sae
        W_dec = torch.randn(d_sae, d_in, generator=g)
        W_dec = W_dec / W_dec.norm(dim=1, keepdim=True)
        self.module = nn.ParameterDict({
            "W_enc": nn.Parameter(W_dec.T.clone()),
            "b_enc": nn.Parameter(torch.zeros(d_sae)),
            "W_dec": nn.Parameter(W_dec),
            "b_dec": nn.Parameter(torch.zeros(d_in)),
        })
        self.mu = np.zeros(d_in, dtype=np.float32)
        self.scale = 1.0

    # ---- core maths ----------------------------------------------------------------
    def encode_t(self, x: Any) -> Any:
        p = self.module
        return _torch().relu((x - p["b_dec"]) @ p["W_enc"] + p["b_enc"])

    def decode_t(self, f: Any) -> Any:
        p = self.module
        return f @ p["W_dec"] + p["b_dec"]

    def _prep(self, x: np.ndarray) -> Any:
        return _torch().as_tensor((x - self.mu) / self.scale, dtype=_torch().float32)

    def encode(self, x: np.ndarray) -> np.ndarray:
        with _torch().no_grad():
            return self.encode_t(self._prep(x)).numpy()

    def reconstruct(self, x: np.ndarray) -> np.ndarray:
        with _torch().no_grad():
            xh = self.decode_t(self.encode_t(self._prep(x))).numpy()
        return xh * self.scale + self.mu

    def decoder_direction(self, feature: int) -> np.ndarray:
        """Feature direction in the *original* activation space."""
        return self.module["W_dec"][feature].detach().numpy() * self.scale

    def metrics(self, x: np.ndarray) -> dict[str, float]:
        xt = self._prep(x)
        with _torch().no_grad():
            f = self.encode_t(xt)
            xh = self.decode_t(f)
            mse = float(((xh - xt) ** 2).mean())
            var = float(((xt - xt.mean(0)) ** 2).mean())
            l0 = float((f > 0).float().sum(1).mean())
            dead = float(((f > 0).sum(0) == 0).float().mean())
        return {"mse": mse, "explained_variance": 1 - mse / var if var > 0 else 0.0, "l0": l0,
                "dead_fraction": dead, "d_sae": self.d_sae}

    def save(self, path: str | Path) -> None:
        torch = _torch()
        torch.save({"state": self.module.state_dict(), "mu": self.mu, "scale": self.scale,
                    "d_in": self.d_in, "d_sae": self.d_sae}, Path(path))

    @classmethod
    def load(cls, path: str | Path) -> SparseAutoencoder:
        blob = _torch().load(Path(path), weights_only=False)
        sae = cls(blob["d_in"], blob["d_sae"])
        sae.module.load_state_dict(blob["state"])
        sae.mu, sae.scale = blob["mu"], blob["scale"]
        return sae


def train_sae(x: np.ndarray, cfg: SAEConfig | None = None) -> tuple[SparseAutoencoder, list[dict[str, float]]]:
    torch = _torch()
    cfg = cfg or SAEConfig()
    torch.manual_seed(cfg.seed)
    x = np.asarray(x, dtype=np.float32)
    sae = SparseAutoencoder(x.shape[1], x.shape[1] * cfg.expansion, seed=cfg.seed)
    if cfg.normalize_inputs:
        sae.mu = x.mean(0)
        # scale so that E||x||^2 = d_in (standard SAE normalisation)
        sae.scale = float(np.sqrt(((x - sae.mu) ** 2).sum(1).mean() / x.shape[1])) or 1.0
    xt = sae._prep(x)
    opt = torch.optim.Adam(sae.module.parameters(), lr=cfg.lr)
    g = torch.Generator().manual_seed(cfg.seed)
    history: list[dict[str, float]] = []
    for epoch in range(cfg.epochs):
        perm = torch.randperm(len(xt), generator=g)
        tot = rec_tot = 0.0
        for s in range(0, len(xt), cfg.batch_size):
            xb = xt[perm[s:s + cfg.batch_size]]
            f = sae.encode_t(xb)
            xh = sae.decode_t(f)
            rec = ((xh - xb) ** 2).sum(-1).mean()
            sparsity = (f * sae.module["W_dec"].norm(dim=1)).sum(-1).mean()
            loss = rec + cfg.l1_coeff * sparsity
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                W = sae.module["W_dec"]
                W.data = W.data / W.data.norm(dim=1, keepdim=True).clamp_min(1e-8)
            tot += float(loss) * len(xb)
            rec_tot += float(rec) * len(xb)
        if epoch == cfg.epochs - 1 or epoch % 10 == 0:
            m = sae.metrics(x)
            m.update({"epoch": epoch, "loss": tot / len(xt), "recon": rec_tot / len(xt)})
            history.append(m)
    log.info("sae trained", **{k: round(v, 4) for k, v in history[-1].items()})
    return sae, history
