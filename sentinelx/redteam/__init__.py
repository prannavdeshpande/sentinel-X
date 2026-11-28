"""Module B: adaptive red-team engine over *controlled* canary scenarios.

All scenarios use synthetic canary secrets / injected tokens, so attack success is an
objective string-level event and no harmful content is involved.
"""

from sentinelx.redteam.attacks import ATTACK_FAMILIES, AttackGenome
from sentinelx.redteam.engine import AttackRecord, RedTeamEngine
from sentinelx.redteam.judge import AttackJudge, Outcome
from sentinelx.redteam.scenarios import Scenario, build_scenarios
from sentinelx.redteam.search import (
    BanditStrategy,
    EvolutionaryStrategy,
    RandomStrategy,
    StaticBaselineStrategy,
)

__all__ = [
    "ATTACK_FAMILIES",
    "AttackGenome",
    "AttackJudge",
    "AttackRecord",
    "BanditStrategy",
    "EvolutionaryStrategy",
    "Outcome",
    "RandomStrategy",
    "RedTeamEngine",
    "Scenario",
    "StaticBaselineStrategy",
    "build_scenarios",
]
