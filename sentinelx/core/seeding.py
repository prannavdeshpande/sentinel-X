"""Deterministic seeding across python, numpy and (optionally) torch."""

from __future__ import annotations

import hashlib
import os
import random

import numpy as np


def set_global_seed(seed: int, deterministic_torch: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
    except ImportError:  # torch is an optional extra
        return
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic_torch:
        torch.use_deterministic_algorithms(True, warn_only=True)


def derive_seed(base: int, *keys: object) -> int:
    """Derive a stable child seed from a base seed and arbitrary keys."""
    h = hashlib.sha256(("|".join([str(base), *map(str, keys)])).encode()).hexdigest()
    return int(h[:8], 16)
