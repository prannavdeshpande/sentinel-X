"""Module C: activation extraction, sparse autoencoders, probes and interventions.

Everything here measures *correlates* of behaviour unless an intervention experiment is
run; see docs/EXPERIMENTS.md (E2) for how correlational vs causal evidence is separated.
"""

from sentinelx.interpretability.activations import ActivationExtractor, get_blocks
from sentinelx.interpretability.analysis import feature_label_association
from sentinelx.interpretability.probes import difference_of_means, probe_layers
from sentinelx.interpretability.sae import SAEConfig, SparseAutoencoder, train_sae

__all__ = [
    "ActivationExtractor",
    "SAEConfig",
    "SparseAutoencoder",
    "difference_of_means",
    "feature_label_association",
    "get_blocks",
    "probe_layers",
    "train_sae",
]
