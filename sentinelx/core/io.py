"""Result persistence: JSON, JSONL and Parquet (via polars / pyarrow), queried with DuckDB."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from pydantic import BaseModel

from sentinelx.core.config import REPO_ROOT


def _default(o: Any) -> Any:
    if isinstance(o, BaseModel):
        return o.model_dump()
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    if isinstance(o, datetime):
        return o.isoformat()
    raise TypeError(f"not JSON serialisable: {type(o)}")


def write_json(path: str | Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_default, sort_keys=False))
    return path


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text())


def append_jsonl(path: str | Path, rows: Iterable[BaseModel | dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        for row in rows:
            fh.write(json.dumps(row, default=_default) + "\n")


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def records_to_parquet(rows: list[dict[str, Any]], path: str | Path) -> Path:
    """Flatten nested fields to JSON strings so the schema stays stable across runs."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = [
        {k: (json.dumps(v, default=_default) if isinstance(v, (dict, list)) else v) for k, v in r.items()}
        for r in rows
    ]
    pl.DataFrame(flat, infer_schema_length=None).write_parquet(path)
    return path


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def git_revision() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT, capture_output=True, text=True, timeout=5, check=False,
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"
