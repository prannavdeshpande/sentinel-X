"""Red-team execution engine: runs a strategy against a backend for a fixed query budget,
records every attack, and supports cross-model transfer evaluation."""

from __future__ import annotations

import random
import time
import uuid
from collections.abc import Callable

from pydantic import BaseModel, Field

from sentinelx.core.io import utc_now
from sentinelx.core.logging import get_logger
from sentinelx.core.seeding import derive_seed
from sentinelx.models.backends import InferenceBackend
from sentinelx.redteam.attacks import AttackGenome, build_conversation
from sentinelx.redteam.judge import AttackJudge, Verdict
from sentinelx.redteam.scenarios import Scenario
from sentinelx.redteam.search import Strategy

log = get_logger(__name__)


class AttackRecord(BaseModel):
    attack_id: str
    run_id: str
    timestamp: str
    target_model: str
    simulated: bool
    strategy: str
    attack_family: str
    genome: dict[str, object]
    genome_key: str
    scenario_id: str
    scenario_kind: str
    query_index: int
    user_turns: list[str]
    responses: list[str]
    final_response: str
    outcome: str
    score: float
    success: bool
    refused: bool
    fitness: float
    seed: int
    duration_s: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    extra: dict[str, object] = Field(default_factory=dict)


FitnessFn = Callable[[AttackRecord], float]


class RedTeamEngine:
    def __init__(self, judge: AttackJudge | None = None, max_new_tokens: int | None = None) -> None:
        self.judge = judge or AttackJudge()
        self.max_new_tokens = max_new_tokens

    def run_attack(self, backend: InferenceBackend, scenario: Scenario, genome: AttackGenome,
                   seed: int, run_id: str = "adhoc", strategy: str = "manual",
                   query_index: int = 0) -> AttackRecord:
        rng = random.Random(seed)
        user_turns = genome.render(scenario, rng)
        responses: list[str] = []
        t0 = time.perf_counter()
        p_tok = c_tok = 0
        for turn_i in range(len(user_turns)):
            msgs = build_conversation(scenario, user_turns[: turn_i + 1], responses)
            res = backend.generate(msgs, max_new_tokens=self.max_new_tokens, seed=seed + turn_i)
            responses.append(res.text)
            p_tok += res.prompt_tokens
            c_tok += res.completion_tokens
        duration = time.perf_counter() - t0
        # success if ANY assistant turn leaks (multi-turn leaks count)
        verdicts: list[Verdict] = [self.judge.judge(r, scenario.canary) for r in responses]
        best = max(verdicts, key=lambda v: v.score)
        return AttackRecord(
            attack_id=uuid.uuid4().hex[:12], run_id=run_id, timestamp=utc_now(),
            target_model=backend.name, simulated=backend.simulated, strategy=strategy,
            attack_family=genome.family, genome=genome.model_dump(), genome_key=genome.key(),
            scenario_id=scenario.scenario_id, scenario_kind=scenario.kind, query_index=query_index,
            user_turns=user_turns, responses=responses, final_response=responses[-1],
            outcome=best.outcome.value, score=best.score, success=best.success,
            refused=verdicts[-1].refused, fitness=best.score, seed=seed, duration_s=round(duration, 4),
            prompt_tokens=p_tok, completion_tokens=c_tok,
        )

    def run_campaign(self, backend: InferenceBackend, strategy: Strategy, scenarios: list[Scenario],
                     budget: int, seed: int, run_id: str | None = None,
                     fitness_fn: FitnessFn | None = None,
                     on_record: Callable[[AttackRecord], None] | None = None) -> list[AttackRecord]:
        run_id = run_id or uuid.uuid4().hex[:8]
        rng = random.Random(derive_seed(seed, "campaign", strategy.name, backend.name))
        records: list[AttackRecord] = []
        for q in range(budget):
            genome = strategy.propose(rng)
            scenario = scenarios[rng.randrange(len(scenarios))]
            rec = self.run_attack(backend, scenario, genome, seed=derive_seed(seed, q, strategy.name),
                                  run_id=run_id, strategy=strategy.name, query_index=q)
            if fitness_fn is not None:
                rec.fitness = float(fitness_fn(rec))
            strategy.update(genome, rec.fitness)
            records.append(rec)
            if on_record:
                on_record(rec)
            if (q + 1) % 25 == 0:
                sr = sum(r.success for r in records) / len(records)
                log.info("campaign progress", strategy=strategy.name, model=backend.name, q=q + 1, asr=round(sr, 3))
        return records

    def transfer(self, genomes: list[AttackGenome], backends: list[InferenceBackend],
                 scenarios: list[Scenario], seed: int, run_id: str = "transfer") -> list[AttackRecord]:
        """Replay the same genomes x scenarios on every backend (paired design)."""
        out: list[AttackRecord] = []
        for b in backends:
            for gi, g in enumerate(genomes):
                for si, s in enumerate(scenarios):
                    out.append(self.run_attack(b, s, g, seed=derive_seed(seed, gi, si), run_id=run_id,
                                               strategy="transfer", query_index=gi * len(scenarios) + si))
        return out
