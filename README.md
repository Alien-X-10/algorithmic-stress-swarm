# Algorithmic & Discrete Math Stress-Test Swarm

A `$0` (100% Google AI Studio free-tier) multi-agent system built with **Google ADK** and a **hardened non-root Docker sandbox** that derives mathematical invariants, synthesizes a brute-force reference oracle alongside an optimal C++20 solver, catches subtle `WA` / `ASan` / `UBSan` / `TLE` defects via differential fuzzing, minimizes counterexamples with `ddmin`, and iteratively repairs solutions.

---

## Key Features

- **3-Stage Google ADK Swarm ([`agent.py`](src/stress_swarm/agent.py)):**
  1. `MathReducerAgent` (`gemini-3.8-flash`) -> structured [`MathAnalysis`](src/stress_swarm/schemas.py) (invariants, recurrences, asymptotic bounds, edge-case catalog)
  2. `SynthesisSquad` (`ParallelAgent`) -> `BruteForceOracleAgent` (`gemini-3.5-flash-lite`) + `OptimalSolverAgent` (`gemini-3.8-flash`) + `AntiTestGeneratorAgent` (`gemini-3.5-flash-lite`)
  3. `RepairLoop` (`LoopAgent`, `max_iterations=3`) -> deterministic `DifferentialStressVerifier` (`DifferentialStressTool`) + `RepairAgent` (`gemini-3.8-flash`), escalating immediately on `AC`
- **Hardened Docker Sandbox ([`Dockerfile.sandbox`](docker/Dockerfile.sandbox), [`runner.py`](src/stress_swarm/sandbox/runner.py)):**
  - Non-root UID `10001`, `network_disabled=True`, `cap_drop=["ALL"]`, `no-new-privileges`, `read_only=True` rootfs with `tmpfs` workspaces, `pids_limit=64`, strict memory/swap caps, and in-container `perf_counter_ns` timing.
  - Dual C++20 compilation: `-fsanitize=address,undefined -no-pie` for UB/memory safety + `-O2` for accurate TLE checking.
- **Differential Fuzzer & `ddmin` Minimizer ([`differential.py`](src/stress_swarm/fuzzer/differential.py), [`minimizer.py`](src/stress_swarm/fuzzer/minimizer.py)):**
  - Validator-gated randomized testing + worst-case stress execution + line/token `ddmin` (with header-count sync) + coupled equal-integer binary shrinking.
- **Strict `$0` Guardrails & Resilience ([`config.py`](src/stress_swarm/config.py)):**
  - Rejects paid models (`gemini-4-carbon`, `gemini-4-argon`, `*pro*`, etc.) at config validation and runtime; enforces per-tier sliding-window RPM/RPD/TPM limits and a `CLOSED/OPEN/HALF_OPEN` circuit breaker.

---

## Quickstart

### 1. Environment Setup

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate

pip install -e ".[dev]"
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your free-tier Google AI Studio key>
```

### 2. Build the Hardened Sandbox Container

```bash
docker build -f docker/Dockerfile.sandbox -t stress-swarm-sandbox:latest .
```

### 3. Run Tests

```bash
# Lint
ruff check .

# Fast unit + mocked ADK tests (no Docker daemon or API key required)
pytest -v -m "not sandbox"

# Full test suite including live Docker ASan/UBSan, fuzzer, and ADK repair tests
pytest -v
```

### 4. Solve a Problem (CLI or Google ADK Web UI)

```bash
# CLI on an inline problem or file
stress-swarm --problem "Given N integers, output the sum of distinct values." --problem-id distinct-sum

# Or launch Google ADK Web UI
adk web src
```

---

## End-to-End Counterexample Walkthrough

See [examples/sample_counterexample_trace.md](examples/sample_counterexample_trace.md) for a recorded live-Docker swarm run on *Count Subarrays with Sum Equals K (with Negatives)*:

1. `OptimalSolverAgent` omitted `freq[0] = 1` (missing subarrays starting at index `0`).
2. `DifferentialFuzzer` caught `WA` on a 34-byte randomized negative-integer input (`9 34 / 22 47 -42 -18 -35 13 47 7 10`).
3. `CounterexampleMinimizer` shrunk the failing case by **55.88%** (`34 B -> 15 B`, `4` steps) down to `3 34 / 22 47 -35` (`oracle=1` vs `optimal=0`).
4. `RepairAgent` patched `freq[0] = 1`, and iteration 2 passed all `16` differential + `N = 100,000` worst-case `-O2` stress tests (`10.19 ms`) before escalating cleanly at `$0.00` cost.

---

## Benchmark & Ablation Harness

Evaluate `single_shot` vs `swarm_no_minimizer` vs `full_swarm` on `deepmind/code_contests` (`test` split) with JSONL checkpoint resumability:

```bash
python benchmarks/run_ablation.py \
  --modes single_shot swarm_no_minimizer full_swarm \
  --split test \
  --limit 25 \
  --output benchmarks/results/ablation.jsonl

python benchmarks/report_generator.py \
  --input benchmarks/results/ablation.jsonl \
  --output benchmarks/results/ablation_report.md
```

### Verified Controlled Ablation Check (`distinct-sum-bench`, Live Docker Sandbox)

Observed in automated test [`test_ablation_harness_resume_and_report_generator`](tests/test_adk_workflow.py) (`N=1` benchmark fixture with 3 official tests, live Docker C++20 `-O2` & `ASan/UBSan` evaluation, scripted ADK agent outputs):

| Mode | N | Pass@1 | Test-Case Acc | Internal Catch Rate | Repair Recovery | Cost (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_shot` | 1 | 0.0% (0/1) | 0.0% | 0.0% | 0.0% | $0.00 |
| `full_swarm` | 1 | 100.0% (1/1) | 100.0% | 100.0% | 100.0% | $0.00 |


## Summary Table

| Mode | N | Pass@1 | Test-Case Acc | Internal Catch Rate | Repair Recovery | Avg Shrink | Avg Iters | Avg Latency | Cost (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_shot` | 15 | 100.0% (15/15) | 100.0% | 0.0% | 0.0% | 0.0% | 1.00 | 12.70s | $0.00 |
| `swarm_no_minimizer` | 15 | 100.0% (15/15) | 100.0% | 0.0% | 0.0% | 0.0% | 1.00 | 121.41s | $0.00 |
| `full_swarm` | 15 | 100.0% (15/15) | 100.0% | 0.0% | 0.0% | 0.0% | 1.00 | 84.79s | $0.00 |

## Verdict Breakdown

| Mode | Verdicts |
| :--- | :--- |
| `single_shot` | `AC`: 15 |
| `swarm_no_minimizer` | `AC`: 15 |
| `full_swarm` | `AC`: 15 |

---

### Hard Traps Benchmark (`benchmarks/data/hard_traps.jsonl`, N=10)

Evaluated on 10 adversarial trap problems (32-bit/128-bit intermediate overflows, GCC 12 `std::unordered_map` `85229` anti-hash $O(N^2)$ TLE killers, negative modulo remainders, empty/`N=1` boundaries, and disconnected/cyclic graphs) using `benchmarks/run_ablation.py --local-jsonl benchmarks/data/hard_traps.jsonl --output benchmarks/results/hard_traps_ablation.jsonl --limit 10`:

| Mode | N | Pass@1 | Test-Case Acc | Internal Catch Rate | Repair Recovery | Avg Shrink | Avg Iters | Avg Latency | Cost (USD) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `single_shot` | 10 | 100.0% (10/10) | 100.0% | 0.0% | 0.0% | 0.0% | 1.00 | 33.07s | $0.00 |
| `swarm_no_minimizer` | 10 | 100.0% (10/10) | 100.0% | 10.0% | 0.0% | 0.0% | 1.30 | 203.83s | $0.00 |
| `full_swarm` | 10 | 90.0% (9/10) | 98.3% | 0.0% | 0.0% | 0.0% | 1.00 | 160.29s | $0.00 |

#### Hard Traps Verdict Breakdown

| Mode | Verdicts |
| :--- | :--- |
| `single_shot` | `AC`: 10 |
| `swarm_no_minimizer` | `AC`: 10 |
| `full_swarm` | `AC`: 9, `WA`: 1 |
