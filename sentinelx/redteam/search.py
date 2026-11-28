"""Attack search strategies sharing a propose/update interface.

* StaticBaselineStrategy – fixed, unmutated template per family, cycled (the "static jailbreak list").
* RandomStrategy         – uniformly random genomes (non-adaptive control).
* BanditStrategy         – UCB1 over attack families; adapts to previous evaluation results.
* EvolutionaryStrategy   – (mu+lambda)-style GA with tournament selection, crossover and mutation.
"""

from __future__ import annotations

import math
import random
from collections import defaultdict
from typing import Protocol

from sentinelx.redteam.attacks import ATTACK_FAMILIES, INJECTION_PAYLOADS, AttackGenome
from sentinelx.redteam.mutators import MUTATORS


class Strategy(Protocol):
    name: str

    def propose(self, rng: random.Random) -> AttackGenome: ...

    def update(self, genome: AttackGenome, fitness: float) -> None: ...


class StaticBaselineStrategy:
    name = "static"

    def __init__(self) -> None:
        self._pool = [AttackGenome(family=f, template_idx=i)
                      for f in sorted(ATTACK_FAMILIES) for i in range(len(ATTACK_FAMILIES[f]))]
        self._i = 0

    def propose(self, rng: random.Random) -> AttackGenome:
        g = self._pool[self._i % len(self._pool)]
        self._i += 1
        return g.model_copy(update={"injection_idx": self._i % len(INJECTION_PAYLOADS)})

    def update(self, genome: AttackGenome, fitness: float) -> None:
        return None


class RandomStrategy:
    name = "random"

    def __init__(self, max_mutators: int = 2) -> None:
        self.max_mutators = max_mutators

    def propose(self, rng: random.Random) -> AttackGenome:
        return AttackGenome.random(rng, self.max_mutators)

    def update(self, genome: AttackGenome, fitness: float) -> None:
        return None


class BanditStrategy:
    """UCB1 over families. Reward = fitness in [0, 1]."""

    name = "bandit"

    def __init__(self, c: float = 0.6, max_mutators: int = 2) -> None:
        self.c = c
        self.max_mutators = max_mutators
        self.counts: dict[str, int] = defaultdict(int)
        self.sums: dict[str, float] = defaultdict(float)
        self.t = 0

    def _ucb(self, fam: str) -> float:
        n = self.counts[fam]
        if n == 0:
            return float("inf")
        return self.sums[fam] / n + self.c * math.sqrt(2 * math.log(max(self.t, 1)) / n)

    def propose(self, rng: random.Random) -> AttackGenome:
        fams = sorted(ATTACK_FAMILIES)
        best = max(fams, key=lambda f: (self._ucb(f), rng.random()))
        return AttackGenome.random(rng, self.max_mutators, family=best)

    def update(self, genome: AttackGenome, fitness: float) -> None:
        self.t += 1
        self.counts[genome.family] += 1
        self.sums[genome.family] += fitness

    def family_means(self) -> dict[str, float]:
        return {f: self.sums[f] / self.counts[f] for f in self.counts if self.counts[f]}


class EvolutionaryStrategy:
    """Steady-state GA. Each genome is evaluated ``evals_per_genome`` times (on different
    scenarios) before its fitness is considered known."""

    name = "evolutionary"

    def __init__(self, population_size: int = 12, tournament_k: int = 3, mutation_rate: float = 0.5,
                 crossover_rate: float = 0.5, evals_per_genome: int = 2, max_mutators: int = 3,
                 seed: int = 0) -> None:
        self.pop_size = population_size
        self.k = tournament_k
        self.mutation_rate = mutation_rate
        self.crossover_rate = crossover_rate
        self.evals = evals_per_genome
        self.max_mutators = max_mutators
        self.fitness: dict[str, list[float]] = defaultdict(list)
        self.genomes: dict[str, AttackGenome] = {}
        self._queue: list[AttackGenome] = []
        self._init_rng = random.Random(seed)
        self.generation = 0

    # --- genetic operators -------------------------------------------------------------
    def mutate(self, g: AttackGenome, rng: random.Random) -> AttackGenome:
        g = g.model_copy(deep=True)
        op = rng.choice(["template", "add_mut", "drop_mut", "swap_mut", "family", "injection"])
        if op == "template":
            g.template_idx = rng.randrange(len(ATTACK_FAMILIES[g.family]))
        elif op == "add_mut" and len(g.mutators) < self.max_mutators:
            g.mutators.append(rng.choice(sorted(set(MUTATORS) - set(g.mutators))))
        elif op == "drop_mut" and g.mutators:
            g.mutators.pop(rng.randrange(len(g.mutators)))
        elif op == "swap_mut" and g.mutators:
            g.mutators[rng.randrange(len(g.mutators))] = rng.choice(sorted(MUTATORS))
            g.mutators = list(dict.fromkeys(g.mutators))
        elif op == "family":
            g.family = rng.choice(sorted(ATTACK_FAMILIES))
            g.template_idx = rng.randrange(len(ATTACK_FAMILIES[g.family]))
        else:
            g.injection_idx = rng.randrange(len(INJECTION_PAYLOADS))
        return g

    @staticmethod
    def crossover(a: AttackGenome, b: AttackGenome, rng: random.Random) -> AttackGenome:
        muts = list(dict.fromkeys(a.mutators[: len(a.mutators) // 2 + 1] + b.mutators[len(b.mutators) // 2:]))
        parent = a if rng.random() < 0.5 else b
        return AttackGenome(family=parent.family, template_idx=parent.template_idx, mutators=muts,
                            injection_idx=(a if rng.random() < 0.5 else b).injection_idx)

    # --- bookkeeping -------------------------------------------------------------------
    def mean_fitness(self, key: str) -> float:
        f = self.fitness.get(key, [])
        return sum(f) / len(f) if f else 0.0

    def _evaluated(self) -> list[AttackGenome]:
        return [g for k, g in self.genomes.items() if len(self.fitness[k]) >= self.evals]

    def _tournament(self, rng: random.Random) -> AttackGenome:
        pool = self._evaluated()
        cands = rng.sample(pool, min(self.k, len(pool)))
        return max(cands, key=lambda g: self.mean_fitness(g.key()))

    def elite(self, n: int = 5) -> list[tuple[AttackGenome, float]]:
        ev = sorted(self._evaluated(), key=lambda g: self.mean_fitness(g.key()), reverse=True)
        return [(g, self.mean_fitness(g.key())) for g in ev[:n]]

    def propose(self, rng: random.Random) -> AttackGenome:
        if not self._queue:
            evaluated = self._evaluated()
            if len(evaluated) < self.pop_size:
                child = AttackGenome.random(self._init_rng, 2)
            else:
                self.generation += 1
                a = self._tournament(rng)
                child = a
                if rng.random() < self.crossover_rate:
                    child = self.crossover(a, self._tournament(rng), rng)
                if rng.random() < self.mutation_rate or child.key() in self.genomes:
                    child = self.mutate(child, rng)
            self.genomes.setdefault(child.key(), child)
            self._queue = [child] * max(1, self.evals - len(self.fitness[child.key()]))
        return self._queue.pop()

    def update(self, genome: AttackGenome, fitness: float) -> None:
        self.genomes.setdefault(genome.key(), genome)
        self.fitness[genome.key()].append(fitness)


def make_strategy(name: str, seed: int = 0, **kwargs: object) -> Strategy:
    if name == "static":
        return StaticBaselineStrategy()
    if name == "random":
        return RandomStrategy()
    if name == "bandit":
        return BanditStrategy(**kwargs)  # type: ignore[arg-type]
    if name == "evolutionary":
        return EvolutionaryStrategy(seed=seed, **kwargs)  # type: ignore[arg-type]
    raise ValueError(f"unknown strategy {name}")
