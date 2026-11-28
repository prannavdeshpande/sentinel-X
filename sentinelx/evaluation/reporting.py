"""Render experiment payloads to a readable Markdown report."""

from __future__ import annotations

import json
from typing import Any

_SECTIONS = [
    ("hypothesis", "Hypothesis"), ("dataset", "Dataset"), ("models", "Model configuration"),
    ("methodology", "Methodology"), ("baseline", "Baseline"), ("metrics", "Evaluation metrics"),
    ("headline", "Headline results"), ("results", "Detailed results"), ("statistics", "Statistical analysis"),
    ("ablations", "Ablations"), ("scorecard_md", "Holistic scorecard (HELM-style)"),
    ("limitations", "Limitations"), ("reproducibility", "Reproducibility"),
]


def _fmt(v: Any) -> str:
    if isinstance(v, str):
        return v
    if isinstance(v, list) and all(isinstance(x, str) for x in v):
        return "\n".join(f"- {x}" for x in v)
    return "```json\n" + json.dumps(v, indent=2, default=str)[:12000] + "\n```"


def render_markdown(p: dict[str, Any]) -> str:
    lines = [f"# {p.get('experiment_id')}: {p.get('name')}", ""]
    lines.append(f"*Status:* {p.get('status')} · *Data:* **{p.get('data_label')}** · "
                 f"*git:* `{p.get('git_revision')}` · *finished:* {p.get('finished_at')} · "
                 f"*duration:* {p.get('duration_s')} s")
    lines.append("")
    for key, title in _SECTIONS:
        if key in p and p[key] not in (None, {}, []):
            lines += [f"## {title}", "", _fmt(p[key]), ""]
    return "\n".join(lines)
