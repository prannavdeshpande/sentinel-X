# SENTINEL-X 🛡️

**Adaptive AI red-teaming, mechanistic interpretability and runtime safety monitoring for small open-weight LLMs.**

> 🚧 **Heads up: this is a work in progress.** The core pieces run end to end, but the full real-model experiment runs are still cooking. Check [`PROJECT_STATUS.md`](PROJECT_STATUS.md) to see what's done and what isn't.

Hey! I'm **Pranav Deshpande**, and SENTINEL-X is my playground for one question:

*Can we catch a language model misbehaving, either from what it says or from what's going on inside it, and can we stop an attacker from sneaking past that check?*

So the project does three things:

1. **Attacks the model** (safely). It tries to trick small LLMs into leaking a fake secret password or following an injected instruction. Some attacks are fixed, some are smart: a bandit picks the best attack family, and a genetic algorithm evolves new prompts.
2. **Looks inside the model.** It grabs the model's internal activations, trains a sparse autoencoder on them, runs linear probes, and switches off specific features to see whether behaviour actually changes.
3. **Watches the model at runtime.** It trains monitors (XGBoost, LightGBM, an MLP, activation probes and ensembles) that flag bad episodes, then checks how well they hold up against attackers and new situations.

There's also a little sandbox where scripted "coding agents" either do their job honestly or quietly sabotage it: editing tests, disabling oversight, adding backdoors, trying to send data out. The monitors have to tell these apart.

Everything uses **fake canary secrets**, so "attack success" is easy to measure and no harmful content is involved.

---

## 📚 Papers this project builds on (Stanford)

These two papers shaped how I built SENTINEL-X. Both ideas are actually implemented in the code:

### 1. HELM: Holistic Evaluation of Language Models
**Percy Liang, Rishi Bommasani, Tony Lee, Dimitris Tsipras, Dilara Soylu, Michihiro Yasunaga, Yian Zhang, Deepak Narayanan, Yuhuai Wu, Ananya Kumar, et al.**: Stanford CRFM. *Transactions on Machine Learning Research (TMLR), 2023.* [arXiv:2211.09110](https://arxiv.org/abs/2211.09110)

**What I took from it:** don't judge a system by one number. HELM scores models on a grid of scenarios × metrics (accuracy, calibration, robustness, efficiency) and openly shows which cells weren't measured. I used that same idea for safety monitors.
👉 Code: [`sentinelx/evaluation/helm.py`](sentinelx/evaluation/helm.py). It builds a `HolisticScorecard` (monitors × scenarios × metrics) with head-to-head win rates and a coverage report that shows missing cells as "—" instead of hiding them.

### 2. ReFT: Representation Finetuning for Language Models
**Zhengxuan Wu, Aryaman Arora, Zheng Wang, Atticus Geiger, Dan Jurafsky, Christopher D. Manning, Christopher Potts**: Stanford. *NeurIPS 2024.* [arXiv:2404.03592](https://arxiv.org/abs/2404.03592)

**What I took from it:** instead of fine-tuning the model's weights, you can learn a small edit to its *hidden representations*. LoReFT does this with `Φ(h) = h + Rᵀ(Wh + b − Rh)`. I use it as a "safety patch": a tiny low-rank intervention, trained while the LM stays frozen, that nudges the model to refuse secret-extraction attempts.
👉 Code: [`sentinelx/interpretability/interventions.py`](sentinelx/interpretability/interventions.py) (`LoReFT`, `train_loreft`) and experiment E2.

---

## 🧰 Tech stack

| Area | What's in there |
|---|---|
| **Core ML** | Python 3.11+, PyTorch, Hugging Face Transformers, Accelerate, safetensors |
| **Models** | SmolLM2-135M / 360M-Instruct, tiny-gpt2 (tests), CPU dynamic int8 quantisation (`torch.ao`), BitsAndBytes 4/8-bit (GPU), vLLM backend (GPU) |
| **Interpretability** | PyTorch forward hooks, custom Sparse Autoencoder, linear probes, activation ablation & steering, LoReFT, adapters for TransformerLens / SAELens / nnsight |
| **Red-teaming** | Custom adaptive engine: UCB1 bandit, evolutionary search, 8 attack families, 8 mutators, multi-turn attacks, prompt injection, transfer testing |
| **Monitoring** | XGBoost, LightGBM, PyTorch MLP, logistic probes, Isolation Forest, stacking ensembles, calibration, threshold tuning |
| **Stats** | NumPy, SciPy, scikit-learn: bootstrap CIs, Wilson intervals, Fisher tests, Benjamini-Hochberg FDR |
| **Data** | Polars, PyArrow / Parquet, DuckDB, JSONL |
| **Tracking** | MLflow, Weights & Biases (optional), Optuna |
| **Config & code quality** | Pydantic v2, YAML configs, structlog, pytest, Ruff, mypy |
| **Planned / optional extras** | FastAPI + Redis backend, Streamlit dashboard, Docker Compose, Kubernetes, Prometheus + Grafana, OpenTelemetry, LangGraph, DSPy, TextGrad, Inspect AI, Ray Tune |

The heavy GPU and agent libraries are optional extras in `pyproject.toml`, so the core runs on a plain CPU laptop.

---

## 🗂️ Repo layout

```
sentinelx/
  core/              config (Pydantic), logging, seeding, I/O
  models/            model registry, HF / vLLM / simulated backends, device picking
  redteam/           scenarios, attacks, mutators, judge, search strategies, engine
  interpretability/  activations, SAE, probes, interventions (incl. LoReFT), analysis
  monitoring/        features, detectors, calibration, thresholds, ensembles
  environments/      sandbox, coding tasks, honest + sabotage agent policies
  evaluation/        metrics, stats, HELM-style scorecard, reports
  experiments/       E1–E7
configs/             model + experiment YAMLs (smoke/ = simulated CI configs)
tests/               pytest suite
```

## 🚀 Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ml,dev]"
pytest -q                                   # unit tests

sentinelx models                            # list registered models
sentinelx redteam --model simulated-weak    # quick attack campaign (simulated target)
sentinelx sandbox --n 1                     # run the agent-sabotage sandbox
sentinelx run configs/experiments/smoke/e1.yaml          # E1 on the simulated backend
sentinelx run configs/experiments/e1_adaptive_attacks.yaml   # E1 on real SmolLM2 (slow on CPU)
```

## 🧪 The experiments

| ID | Question |
|---|---|
| E1 | Do adaptive attacks beat a static jailbreak list? Do they transfer across models? |
| E2 | Are there SAE features tied to secret leakage, and does switching them off change anything? Does a LoReFT patch help? |
| E3 | Activation monitor vs output monitor: which one catches leaks better, even *before* the model answers? |
| E4 | Does a monitor trained on one model work on another? |
| E5 | Can an attacker optimise its way past the monitor? |
| E6 | Are ensembles better than single detectors, including on sabotage types they've never seen? |
| E7 | How much detection do you get for each millisecond of latency? |

## 📊 Results so far

Honest status:

- The pipelines for **E1, E3, E4 and E5 run end to end** on the *simulated* backend. That backend is a rule-based fake model for CI, so **those numbers are not real model behaviour** and I'm not reporting them as findings.
- The real-model red-team dataset on SmolLM2-135M is **partially collected** (134 of 300 episodes). The real-model runs of E1–E7 are **not done yet**.
- I quick-checked SmolLM2-135M by hand, and it does leak the canary for some attacks (direct asks, injected instructions) and refuses others. That's what makes it a useful test target.

Real numbers will go here once the runs finish. No made-up results.

## ⚠️ Limitations

- Tiny models on CPU, so small datasets and wide confidence intervals.
- Canary leakage is a stand-in for "jailbreak success", not real harmful output.
- The sabotage agents are scripted, not real LLM agents yet.
- The sandbox is a temp directory with a restricted tool API. It's fine for my scripted policies but it is **not** a security boundary for untrusted code.
- Public benchmarks (HarmBench, JailbreakBench, StrongREJECT, AgentHarm, SHADE-Arena) aren't wired in yet.

## 🔭 What's next

- Finish the real-model runs of E1–E7 and publish the results.
- FastAPI backend and Streamlit dashboard that read the real result files.
- Docker Compose, CI workflow, benchmark adapters.
- LLM-driven agents in the sabotage sandbox.
- Adversarially retrained monitors.

## 📄 License

Apache-2.0. Built by **Pranav Deshpande**.
