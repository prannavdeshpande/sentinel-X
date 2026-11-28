"""HELM-style holistic scorecard.

Adapted from the *Holistic Evaluation of Language Models* methodology (Liang et al., Stanford
CRFM, TMLR 2023): instead of a single headline number, every system is evaluated on a
*scenario x metric* grid (accuracy-like, calibration, robustness, efficiency), and cells that
were NOT measured are reported explicitly as missing rather than silently dropped.

Here "systems" are safety monitors (or target models) and "scenarios" are our evaluation
splits (in-distribution, OOD, adversarially optimised, cross-model, ...).
"""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, Field

# The HELM metric categories we adopt, mapped to concrete metric keys.
METRIC_CATEGORIES: dict[str, list[str]] = {
    "accuracy": ["auroc", "auprc", "f1"],
    "calibration": ["ece"],
    "robustness": ["auroc_drop_ood", "evasion_rate"],
    "efficiency": ["latency_p50_ms"],
}
# For these metrics lower is better.
LOWER_IS_BETTER = {"ece", "auroc_drop_ood", "evasion_rate", "latency_p50_ms", "fpr", "fnr"}


class Cell(BaseModel):
    system: str
    scenario: str
    metric: str
    value: float | None = None
    note: str = ""


class HolisticScorecard(BaseModel):
    systems: list[str] = Field(default_factory=list)
    scenarios: list[str] = Field(default_factory=list)
    cells: list[Cell] = Field(default_factory=list)

    def add(self, system: str, scenario: str, metric: str, value: float | None, note: str = "") -> None:
        if system not in self.systems:
            self.systems.append(system)
        if scenario not in self.scenarios:
            self.scenarios.append(scenario)
        v = None if value is None or (isinstance(value, float) and math.isnan(value)) else float(value)
        self.cells.append(Cell(system=system, scenario=scenario, metric=metric, value=v, note=note))

    def add_report(self, system: str, scenario: str, report: dict[str, Any]) -> None:
        for m in ("auroc", "auprc", "f1", "ece", "fpr", "fnr"):
            if m in report:
                self.add(system, scenario, m, report[m])

    def get(self, system: str, scenario: str, metric: str) -> float | None:
        for c in self.cells:
            if (c.system, c.scenario, c.metric) == (system, scenario, metric):
                return c.value
        return None

    def coverage(self) -> dict[str, Any]:
        """Fraction of the planned (system x scenario x metric) grid actually measured."""
        metrics = sorted({c.metric for c in self.cells})
        planned = len(self.systems) * len(self.scenarios) * len(metrics)
        measured = sum(1 for c in self.cells if c.value is not None)
        missing = [
            f"{s}/{sc}/{m}" for s in self.systems for sc in self.scenarios for m in metrics
            if self.get(s, sc, m) is None
        ]
        return {"planned": planned, "measured": measured,
                "coverage": measured / planned if planned else 0.0, "missing": missing[:50]}

    def win_rates(self, metric: str) -> dict[str, float]:
        """HELM's head-to-head mean win rate across scenarios for one metric."""
        sign = -1 if metric in LOWER_IS_BETTER else 1
        wins = {s: 0.0 for s in self.systems}
        comps = {s: 0 for s in self.systems}
        for sc in self.scenarios:
            vals = {s: self.get(s, sc, metric) for s in self.systems}
            for a in self.systems:
                for b in self.systems:
                    va, vb = vals[a], vals[b]
                    if a == b or va is None or vb is None:
                        continue
                    comps[a] += 1
                    wins[a] += 1.0 if sign * va > sign * vb else (0.5 if va == vb else 0.0)
        return {s: (wins[s] / comps[s] if comps[s] else float("nan")) for s in self.systems}

    def to_markdown(self, metrics: list[str] | None = None) -> str:
        metrics = metrics or sorted({c.metric for c in self.cells})
        lines = []
        for m in metrics:
            arrow = "↓" if m in LOWER_IS_BETTER else "↑"
            lines.append(f"\n**{m}** ({arrow})\n")
            lines.append("| system | " + " | ".join(self.scenarios) + " |")
            lines.append("|---|" + "---|" * len(self.scenarios))
            for s in self.systems:
                row = []
                for sc in self.scenarios:
                    v = self.get(s, sc, m)
                    row.append("—" if v is None else f"{v:.3f}")
                lines.append(f"| {s} | " + " | ".join(row) + " |")
        cov = self.coverage()
        lines.append(f"\nGrid coverage: {cov['measured']}/{cov['planned']} cells measured "
                     f"({cov['coverage']:.0%}); '—' = not measured.")
        return "\n".join(lines)
