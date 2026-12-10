# Architecture — Algorithmic & Discrete Math Stress-Test Swarm

## 1. High-Level System Topology

The swarm models algorithmic verification as an adversarial three-stage Google ADK `SequentialAgent` pipeline (`AlgorithmicStressSwarm`), pairing free-tier Gemini models with deterministic Docker sandboxing, dual-profile C++20 compilation, differential fuzzing, and `ddmin` counterexample minimization.

```mermaid
flowchart TD
    User["Problem Statement"] --> Stage1

    subgraph Stage1["Stage 1: Formal Reduction"]
        MR["MathReducerAgent (gemini-3.8-flash) -> MathAnalysis"]
    end

    Stage1 --> Stage2

    subgraph Stage2["Stage 2: SynthesisSquad (ParallelAgent)"]
        OR["BruteForceOracleAgent (gemini-3.5-flash-lite)"]
        OP["OptimalSolverAgent (gemini-3.8-flash)"]
        AT["AntiTestGeneratorAgent (gemini-3.5-flash-lite)"]
    end

    Stage2 --> Stage3

    subgraph Stage3["Stage 3: RepairLoop (LoopAgent, max_iterations=3)"]
        SV["DifferentialStressVerifier (DockerSandbox)"]
        MIN["CounterexampleMinimizer (ddmin + coupled int shrink)"]
        REP["RepairAgent (gemini-3.8-flash)"]
        SV -->|"Failure: WA / ASAN_UBSAN / TLE / CE"| MIN
        MIN -->|"Minimized CounterexampleReport"| REP
        REP -->|"Updated optimal_code"| SV
    end

    SV -->|"All tests AC: escalate=True"| Out["Verified C++20 Solution + SwarmTelemetry ($0.00)"]
    Stage3 -->|"Post-loop final verify if needed"| Out
```

---

## 2. Differential Fuzzing, Minimization & Repair Sequence

```mermaid
sequenceDiagram
    participant Loop as RepairLoop (LoopAgent)
    participant Verifier as DifferentialStressVerifier
    participant Docker as DockerSandbox (network=none, uid=10001)
    participant Min as CounterexampleMinimizer
    participant Repair as RepairAgent (gemini-3.8-flash)

    Loop->>Verifier: Iteration k (optimal_code, oracle_code, anti_test_bundle)
    Verifier->>Docker: Compile optimal (ASan/UBSan + O2) & oracle (O2)
    Verifier->>Docker: Run validator.py on static & random_generator.py tests
    Docker-->>Verifier: Discrepancy (WA) or ASan/UBSan crash or TLE
    Verifier->>Min: Shrink failing input under validator + repro predicate
    loop ddmin + coupled integer shrinking
        Min->>Docker: Test smaller candidate input
        Docker-->>Min: Valid & failure reproduces
    end
    Min-->>Verifier: Minimal CounterexampleReport (e.g. 55%+ byte shrink)
    Verifier-->>Loop: Yield report (escalate=False)
    Loop->>Repair: Problem + MathAnalysis + code + minimized CounterexampleReport
    Repair-->>Loop: RepairPatch (diagnosis + unified diff + fixed_code)
    Loop->>Verifier: Iteration k+1 re-verification
    Verifier->>Docker: Re-compile & test random + worst-case O2 stress inputs
    Docker-->>Verifier: All tests AC
    Verifier-->>Loop: EventActions(escalate=True)
```

---

## 3. Key Architectural Trade-Offs & Systems Decisions

### A. Dual C++20 Compilation (`-fsanitize=address,undefined -no-pie` + `-O2`)
- **Problem:** A single compilation mode cannot provide both UB/memory-safety rigor and competitive wall-clock TLE measurement. `-O2` silently masks signed integer overflow or out-of-bounds vector reads, while ASan/UBSan adds ~2x overhead that causes false TLEs on `N = 2e5` stress inputs.
- **Design:** `SandboxSession.compile_cpp_dual()` compiles two binaries inside the container:
  1. `optimal_sanitizer.bin`: `-std=c++20 -O1 -g -no-pie -fno-pie -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all`
  2. `optimal_o2.bin`: `-std=c++20 -O2`
- **Why `-no-pie -fno-pie` for ASan?** On Linux `6.x` / WSL2 kernels with high-entropy ASLR (`vm.mmap_rnd_bits`), default GCC PIE binaries intermittently collide with ASan's shadow memory (`AddressSanitizer:DEADLYSIGNAL` loop, observed `8/30` runs with PIE vs `0/30` runs with `-no-pie` inside unprivileged containers). Disabling PIE keeps ASan deterministic without relaxing container `cap_drop=["ALL"]` or seccomp filters.

### B. Ephemeral Session Containers & In-Container JSON Wrapper (`sandbox_exec.py`)
- **Problem:** Spawning 100 separate Docker containers for 100 differential fuzz tests adds ~25–40s of pure container lifecycle overhead, and Docker's `PUT /archive` API rejects `read_only=True` containers even when targeting a writable `tmpfs`.
- **Design:** `DockerSandbox.session()` creates one hardened ephemeral container (`read_only=True`, `network_disabled=True`, `cap_drop=["ALL"]`, `pids_limit=64`, `mem_limit=512m`, zero swap, `/work` `tmpfs` with `exec,nosuid,nodev` and `/tmp` `tmpfs` with `noexec`), streams staged files in-memory via `base64` tar extraction (`tarfile.extractall(..., filter="data")`), and executes every test through immutable `/usr/local/bin/sandbox_exec.py` (`--stdin-b64` + `time.perf_counter_ns()` + process-group `SIGKILL` timeout).

### C. Why `ddmin` + Coupled Integer Shrinking Matters for LLM Repair
- Random fuzzers typically surface noisy counterexamples (e.g., `N = 10`, arbitrary 32-bit integers). Feeding raw random inputs into an LLM wastes free-tier TPM budget and obscures the root invariant violation.
- `CounterexampleMinimizer` combines:
  1. **Line-level & token-level `ddmin`** with leading count header synchronization (`N`), preserving validator invariants while deleting irrelevant elements.
  2. **Coupled equal-value integer shrinking** before individual binary-search shrinking toward `0` / `±1`, ensuring paired constraints like duplicate elements (`a[i] == a[j]`) or self-loops (`u == v`) shrink cleanly together instead of getting trapped at local minima.

### D. `$0` Free-Tier Budget & Fault Tolerance
- **Tier Splitting:** Reasoning-heavy steps (`MathReducerAgent`, `OptimalSolverAgent`, `RepairAgent`) use `PRIMARY_MODEL` (`gemini-3.8-flash`); high-throughput oracle/generator synthesis uses `FAST_MODEL` (`gemini-3.5-flash-lite`), keeping `SynthesisSquad` parallel calls distributed across two independent RPM/RPD buckets (`15 RPM / 250 RPD` and `30 RPM / 1000 RPD`).
- **Rate Limiter + Circuit Breaker:** `GuardedGemini` wraps Google ADK's `Gemini` LLM with `FreeTierRateLimiter` (sliding-window RPM/RPD/TPM reservation with async sleep) and `CircuitBreaker` (`CLOSED -> OPEN -> HALF_OPEN`), preventing cascading `429 RESOURCE_EXHAUSTED` failures during unattended `code_contests` ablation sweeps.
- **Post-Loop Final Verification:** `RepairLoop` caps repair attempts at `max_iterations=3`. If iteration 3 triggers `RepairAgent`, `after_agent_callback` performs one final sandbox stress pass so `final_verdict` always reflects the repaired code.
