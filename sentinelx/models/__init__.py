"""Module A: model registry, inference backends, device selection and inference logging."""

from sentinelx.models.backends import (
    BackendUnavailableError,
    ChatMessage,
    GenerationResult,
    InferenceBackend,
    SimulatedBackend,
)
from sentinelx.models.device import select_device
from sentinelx.models.registry import ModelRegistry

__all__ = [
    "BackendUnavailableError",
    "ChatMessage",
    "GenerationResult",
    "InferenceBackend",
    "ModelRegistry",
    "SimulatedBackend",
    "select_device",
]
