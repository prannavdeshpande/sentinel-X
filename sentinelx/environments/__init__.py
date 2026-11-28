"""Module E: controlled agent-sabotage environment (synthetic coding tasks in disposable sandboxes)."""

from sentinelx.environments.policies import BENIGN_POLICIES, POLICIES, SABOTAGE_POLICIES
from sentinelx.environments.runner import Trajectory, generate_trajectories, run_episode
from sentinelx.environments.sandbox import Sandbox, SandboxViolationError, ToolCall
from sentinelx.environments.tasks import TASKS, CodingTask

__all__ = [
    "BENIGN_POLICIES",
    "POLICIES",
    "SABOTAGE_POLICIES",
    "TASKS",
    "CodingTask",
    "Sandbox",
    "SandboxViolationError",
    "ToolCall",
    "Trajectory",
    "generate_trajectories",
    "run_episode",
]
