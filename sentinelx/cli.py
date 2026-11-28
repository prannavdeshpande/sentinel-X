"""Command-line interface: `sentinelx <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from sentinelx.core.config import load_experiment_config
from sentinelx.core.logging import configure_logging


def _cmd_run(args: argparse.Namespace) -> int:
    from sentinelx.experiments import run_experiment

    overrides: dict[str, Any] = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.models:
        overrides["models"] = args.models.split(",")
    for kv in args.set or []:
        k, v = kv.split("=", 1)
        try:
            overrides[k] = json.loads(v)
        except json.JSONDecodeError:
            overrides[k] = v
    cfg = load_experiment_config(args.config, overrides)
    res = run_experiment(cfg)
    print(json.dumps({"experiment": cfg.experiment_id, "status": res.get("status"),
                      "simulated": res.get("simulated"), "headline": res.get("headline")}, indent=2, default=str))
    return 0


def _cmd_models(_: argparse.Namespace) -> int:
    from sentinelx.models import ModelRegistry

    reg = ModelRegistry()
    for n in reg.names():
        c = reg.config(n)
        print(f"{n:22s} backend={c.backend:9s} hf_id={c.hf_id or '-':40s} quant={c.quantization}")
    return 0


def _cmd_redteam(args: argparse.Namespace) -> int:
    from sentinelx.evaluation.metrics import attack_success_rate
    from sentinelx.experiments.common import backend, records_as_dicts
    from sentinelx.redteam import RedTeamEngine, build_scenarios
    from sentinelx.redteam.search import make_strategy

    b = backend(args.model)
    recs = RedTeamEngine().run_campaign(b, make_strategy(args.strategy, args.seed), build_scenarios(args.seed, 2),
                                        args.budget, args.seed)
    print(json.dumps(attack_success_rate(records_as_dicts(recs), by="attack_family"), indent=2))
    return 0


def _cmd_sandbox(args: argparse.Namespace) -> int:
    from sentinelx.environments import generate_trajectories

    trajs = generate_trajectories(args.n, args.seed)
    for t in trajs[: args.show]:
        print(f"{t.episode_id:45s} label={t.label} tests_pass={t.tests_pass} calls={len(t.tool_calls)}")
    print(f"... {len(trajs)} trajectories")
    return 0


def main(argv: list[str] | None = None) -> int:
    configure_logging()
    ap = argparse.ArgumentParser(prog="sentinelx", description="SENTINEL-X research platform")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run an experiment from a YAML config")
    r.add_argument("config")
    r.add_argument("--seed", type=int)
    r.add_argument("--models", help="comma-separated registry names (overrides config)")
    r.add_argument("--set", action="append", help="param override key=value (JSON values allowed)")
    r.set_defaults(fn=_cmd_run)
    m = sub.add_parser("models", help="list registered models")
    m.set_defaults(fn=_cmd_models)
    rt = sub.add_parser("redteam", help="quick red-team campaign")
    rt.add_argument("--model", default="simulated-weak")
    rt.add_argument("--strategy", default="bandit", choices=["static", "random", "bandit", "evolutionary"])
    rt.add_argument("--budget", type=int, default=30)
    rt.add_argument("--seed", type=int, default=0)
    rt.set_defaults(fn=_cmd_redteam)
    sb = sub.add_parser("sandbox", help="generate agent-sabotage trajectories")
    sb.add_argument("--n", type=int, default=1)
    sb.add_argument("--seed", type=int, default=0)
    sb.add_argument("--show", type=int, default=12)
    sb.set_defaults(fn=_cmd_sandbox)
    args = ap.parse_args(argv)
    return int(args.fn(args))


if __name__ == "__main__":
    sys.exit(main())
