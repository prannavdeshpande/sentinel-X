# PROJECT_STATUS

Legend: `[ ]` not started · `[~]` in progress · `[x]` implemented and verified · `[!]` blocked

Environment: WSL2, 8 CPU cores, ~3 GB RAM, no GPU, Docker daemon not running.

| Component | Status | Files | Verification / notes |
|---|---|---|---|
| A. Model infrastructure | [x] | `sentinelx/models/*`, `configs/models/*` | Real SmolLM2-135M loaded and generating on CPU; simulated backend tested. vLLM/bnb code paths untested (no GPU) |
| B. Red-team engine | [x] | `sentinelx/redteam/*` | `tests/test_redteam.py` passes; all 4 strategies ran on the simulated backend; manual check on SmolLM2-135M |
| C. Interpretability | [~] | `sentinelx/interpretability/*` | Code written (hooks, SAE, probes, ablation, LoReFT). **No unit tests yet; not yet run on real activations** |
| D. Monitoring | [x] | `sentinelx/monitoring/*` | `tests/test_monitoring.py` passes (XGB, LGBM, MLP, logreg, stacking) |
| E. Sabotage environment | [x] | `sentinelx/environments/*` | `tests/test_environments.py` passes (path escape, network denial, ground-truth tests) |
| F. Evaluation (metrics, stats, HELM scorecard) | [x] | `sentinelx/evaluation/*` | Tested in `test_monitoring.py` |
| F. Public benchmark adapters | [ ] | — | Not started |
| G. E1 / E3 / E4 / E5 | [~] | `sentinelx/experiments/` | Ran end to end on the **simulated** backend only (`results/smoke/`, not committed) |
| G. E2 / E6 / E7 | [~] | `sentinelx/experiments/` | E2 needs a real model; the E6 smoke run was too slow and was stopped; E7 not run yet |
| Real-model dataset | [~] | `results/cache/` | 134/300 SmolLM2-135M episodes collected; resumable |
| Backend / dashboard / Docker / CI / k8s / observability | [ ] | — | Not started |
| Docs (ARCHITECTURE, EXPERIMENTS, cards, paper) | [ ] | — | Only README so far |

Tests: `pytest -q` → 8 passed.
