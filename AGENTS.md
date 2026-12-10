# AGENTS.md — Workspace Rules, Commands, and Safety Constraints

## Overview
This repository implements the **Algorithmic & Discrete Math Stress-Test Swarm**, a `$0` (100% Google AI Studio free-tier) multi-agent system built on **Google ADK** (`SequentialAgent` -> `ParallelAgent` -> `LoopAgent`) and a hardened **Docker** C++20/Python 3.12 sandbox.

---

## Mandatory Operating & Cost Guardrails
1. **Strict `$0` Free-Tier Routing:**
   - Complex synthesis, discrete-math reduction, and repair agents (`MathReducerAgent`, `OptimalSolverAgent`, `RepairAgent`) MUST route exclusively to `PRIMARY_MODEL` (default: `gemini-3.8-flash`).
   - Fast auxiliary agents (`BruteForceOracleAgent`, `AntiTestGeneratorAgent`) MUST route exclusively to `FAST_MODEL` (default: `gemini-3.5-flash-lite`).
   - Paid-only models (`gemini-4-carbon`, `gemini-4-argon`, `*pro*`, `ultra`, third-party paid APIs) are blocked at validation time by `validate_free_tier_model()` in `src/stress_swarm/config.py`.
2. **Hardened Sandbox Isolation:**
   - NEVER compile or execute LLM-generated C++ or Python code directly on the host OS.
   - All untrusted compilation, validation, generation, and execution MUST run through `DockerSandbox` (`src/stress_swarm/sandbox/runner.py`) inside `stress-swarm-sandbox:latest` with:
     - `network_disabled=True`
     - `cap_drop=["ALL"]`
     - `security_opt=["no-new-privileges:true"]`
     - `read_only=True` root filesystem (ephemeral `tmpfs` at `/work` and `/tmp`)
     - Non-root UID/GID (`10001:10001`)
     - Memory (`512m`, zero swap), CPU (`1` vCPU), and PID (`64`) limits
3. **Secrets & Repo Hygiene:**
   - Never commit `.env` or print `GEMINI_API_KEY`. Copy `.env.example` to `.env` locally.

---

## Standard Commands

```bash
# 1. Install package & dev dependencies
python -m venv .venv
.venv/Scripts/pip install -e ".[dev]"   # Windows
# source .venv/bin/activate && pip install -e ".[dev]"   # Linux/macOS

# 2. Build hardened Docker sandbox image
docker build -f docker/Dockerfile.sandbox -t stress-swarm-sandbox:latest .

# 3. Lint & unit/mock tests (no Docker or API key required)
ruff check .
pytest -v -m "not sandbox"

# 4. Full test suite (requires running Docker daemon)
pytest -v

# 5. Launch Google ADK Web UI
adk web src

# 6. Solve & stress-test a single problem via CLI
stress-swarm --problem-file problem.txt --problem-id sample-1 --save-code solution.cpp

# 7. Run resumable ablation benchmark & generate Markdown report
python benchmarks/run_ablation.py --limit 25 --output benchmarks/results/ablation.jsonl
python benchmarks/report_generator.py --input benchmarks/results/ablation.jsonl
```
