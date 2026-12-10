# End-to-End Swarm Counterexample & Repair Trace

This trace was recorded executing the Google ADK `AlgorithmicStressSwarm` against the live hardened Docker sandbox (`stress-swarm-sandbox:latest`, `network_disabled=True`, `read_only=True`, `cap_drop=["ALL"]`, non-root UID `10001`).

- **Problem ID:** `subarray-sum-k-negatives`
- **Problem Statement:** Given an integer array `A` of length `N` (`1 <= N <= 200,000`, `-10^9 <= A[i] <= 10^9`) and target `K` (`-10^14 <= K <= 10^14`), count all non-empty contiguous subarrays whose sum equals `K`.
- **Models Routed:** `primary=gemini-3.8-flash` (`MathReducerAgent`, `OptimalSolverAgent`, `RepairAgent`), `fast=gemini-3.5-flash-lite` (`BruteForceOracleAgent`, `AntiTestGeneratorAgent`)
- **Final Verdict:** `AC` (`iterations_used=2`, `estimated_cost_usd=$0.00`)

---

## Stage 1 — `MathReducerAgent` (`gemini-3.8-flash`)

```json
{
  "problem_summary": "Count contiguous non-empty subarrays of A[0..N-1] summing to K.",
  "input_constraints": ["1 <= N <= 200000", "-10^9 <= A[i] <= 10^9", "-10^14 <= K <= 10^14"],
  "invariants": [
    "Subarray sum(L..R) == pref[R+1] - pref[L]; therefore pref[L] == pref[R+1] - K."
  ],
  "recurrences_or_observations": [
    "Two-pointer sliding window is INVALID because A[i] can be negative or zero.",
    "Prefix sums must use 64-bit long long to prevent signed overflow.",
    "Initialize freq[0] = 1 before scanning to count subarrays starting at index 0."
  ],
  "target_time_complexity": "O(N)",
  "target_space_complexity": "O(N)",
  "edge_case_catalog": [
    "K = 0 with negative/positive cancellation",
    "Subarray starting at index 0",
    "All negative elements",
    "Large sums exceeding 32-bit int"
  ],
  "algorithmic_strategy": "Single pass prefix-sum frequency hash map (unordered_map<long long, long long>).",
  "brute_force_strategy": "Double nested loop over all (L, R) pairs in O(N^2)."
}
```

---

## Stage 2 — `SynthesisSquad` (`ParallelAgent`)

Initial `OptimalSolverAgent` C++20 output (contains a classic off-by-one bug: missing `freq[0] = 1` for prefix sums starting at index `0`):

```cpp
#include <iostream>
#include <unordered_map>
#include <vector>
int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int n; long long k;
    if (!(std::cin >> n >> k)) return 0;
    std::unordered_map<long long, long long> freq;
    long long pref = 0;
    long long ans = 0;
    for (int i = 0; i < n; ++i) {
        long long x;
        std::cin >> x;
        pref += x;
        if (auto it = freq.find(pref - k); it != freq.end()) {
            ans += it->second;
        }
        freq[pref]++;
    }
    std::cout << ans << "\n";
    return 0;
}
```

---

## Stage 3 (Iteration 1) — Differential Stress Test & `ddmin` Counterexample Minimization

`DifferentialFuzzer` compiled `optimal_asan.bin` (`-fsanitize=address,undefined -no-pie`), `optimal_o2.bin` (`-O2`), and `oracle_o2.bin`, validated randomized generator inputs in Docker, and detected `WA` on the first random case. `CounterexampleMinimizer` (`ddmin` + header count sync) reduced the failing test case in 4 shrink steps:

| Metric | Value |
| :--- | :--- |
| **Verdict** | `WA` (`wrong_answer`) |
| **Original Failing Input (34 bytes)** | `9 34` / `22 47 -42 -18 -35 13 47 7 10` |
| **Minimized Counterexample (15 bytes)** | `3 34` / `22 47 -35` |
| **Byte Reduction** | `55.88%` (`34 B -> 15 B`, `4` minimizer steps) |
| **Brute-Force Oracle Output** | `1` (`22 + 47 - 35 == 34`, prefix `[0..2]`) |
| **Optimal Solver Output** | `0` (missed prefix `[0..2]` because `freq[0]` was absent) |
| **ASan/UBSan Execution Time** | `5.956 ms` |

---

## Stage 3 (Iteration 1 Repair) — `RepairAgent` (`gemini-3.8-flash`)

`RepairAgent` consumed the minimized 15-byte counterexample (`3 34\n22 47 -35\n`) and emitted `RepairPatch`:

- **Diagnosis:** Missing `freq[0] = 1` base count for empty prefix before index `0`.
- **Root Cause:** Subarrays starting at index `0` satisfy `pref[R] == K`, requiring `pref - K == 0` to exist in `freq` initially.

```diff
--- optimal_initial.cpp
+++ optimal_repaired.cpp
@@ -7,6 +7,8 @@
     int n; long long k;
     if (!(std::cin >> n >> k)) return 0;
     std::unordered_map<long long, long long> freq;
+    freq.reserve(static_cast<size_t>(n) * 2);
+    freq[0] = 1;
     long long pref = 0;
     long long ans = 0;
     for (int i = 0; i < n; ++i) {
```

---

## Stage 3 (Iteration 2) — Re-Verification & `escalate=True`

`DifferentialStressVerifier` re-compiled the repaired code (`ASan/UBSan` + `-O2`) inside Docker and executed all `16` validated cases (`15` randomized differential tests + `1` worst-case `N = 100,000` stress input):

- **Verdict:** `AC` (`tests_run=16`, `invalid_tests_filtered=0`)
- **Worst-Case `-O2` Latency (`N = 100,000`):** `10.19 ms` (well under `2000 ms` TL)
- **Loop Termination:** `EventActions(escalate=True)` exited `RepairLoop` cleanly after 2 verification passes
- **Total Cost:** `$0.00`
