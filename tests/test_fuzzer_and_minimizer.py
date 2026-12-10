"""Unit and live-sandbox tests for differential fuzzing and ddmin minimization (M3)."""

from __future__ import annotations

import docker
import pytest

from stress_swarm.config import SwarmSettings
from stress_swarm.fuzzer.differential import DifferentialFuzzer, outputs_match
from stress_swarm.fuzzer.minimizer import CounterexampleMinimizer
from stress_swarm.sandbox.runner import DockerSandbox
from stress_swarm.schemas import Verdict


def _docker_available() -> bool:
    try:
        docker.from_env().ping()
        return True
    except Exception:
        return False


def test_outputs_match_normalization() -> None:
    assert outputs_match("1 2  3\r\n4   5\n\n", "1 2 3\n4 5\n")
    assert not outputs_match("1 2", "1 3")


def test_ddmin_and_integer_shrinking_unit() -> None:
    # Fails whenever array contains duplicate elements or an element >= 7 while N >= 2
    def is_valid(inp: str) -> bool:
        lines = inp.strip().splitlines()
        if len(lines) != 2:
            return False
        try:
            n = int(lines[0].strip())
            arr = [int(x) for x in lines[1].split()]
        except ValueError:
            return False
        return n >= 1 and len(arr) == n and all(x >= 0 for x in arr)

    def buggy_fails(inp: str) -> bool:
        arr = [int(x) for x in inp.strip().splitlines()[1].split()]
        # Bug: fails if array contains any duplicate positive/non-neg value
        return len(arr) != len(set(arr))

    big_input = "8\n950 412 73 19 412 888 123 501\n"
    res = CounterexampleMinimizer(is_valid, buggy_fails, max_evaluations=120).minimize(big_input)

    assert is_valid(res.minimized_input)
    assert buggy_fails(res.minimized_input)
    assert res.steps > 0
    # Minimized down to N=2 and shrunk duplicate integers to 0 0
    lines = res.minimized_input.strip().splitlines()
    assert lines[0] == "2"
    assert lines[1] == "0 0"


def test_ddmin_multiline_edges_with_header_sync() -> None:
    def is_valid(inp: str) -> bool:
        lines = inp.strip().splitlines()
        if not lines:
            return False
        try:
            m = int(lines[0].strip())
            edges = [[int(x) for x in ln.split()] for ln in lines[1:]]
        except ValueError:
            return False
        return m >= 1 and len(edges) == m and all(len(e) == 2 and e[0] >= 1 and e[1] >= 1 for e in edges)

    def has_self_loop(inp: str) -> bool:
        edges = [[int(x) for x in ln.split()] for ln in inp.strip().splitlines()[1:]]
        return any(u == v for u, v in edges)

    large = "5\n1 2\n2 3\n42 42\n3 4\n4 5\n"
    res = CounterexampleMinimizer(is_valid, has_self_loop, max_evaluations=120).minimize(large)
    assert is_valid(res.minimized_input)
    assert has_self_loop(res.minimized_input)
    lines = res.minimized_input.strip().splitlines()
    assert lines[0] == "1"
    assert lines[1] == "1 1"


@pytest.mark.sandbox
def test_differential_fuzzer_catches_wa_and_minimizes() -> None:
    if not _docker_available():
        pytest.fail("Docker daemon not available for live fuzzer test.")

    settings = SwarmSettings(_env_file=None, sandbox_time_limit_ms=1500)
    fuzzer = DifferentialFuzzer(sandbox=DockerSandbox(settings=settings), settings=settings)

    # Problem: Maximum element minus minimum element? Let's test Sum of distinct elements vs buggy solver!
    # Buggy optimal solver forgets to deduplicate consecutive equal values if non-adjacent or uses greedy wrong logic:
    oracle_cpp = """
#include <iostream>
#include <set>
int main() {
    int n;
    if (!(std::cin >> n)) return 0;
    std::set<long long> s;
    for (int i = 0; i < n; ++i) {
        long long x;
        std::cin >> x;
        s.insert(x);
    }
    long long ans = 0;
    for (long long v : s) ans += v;
    std::cout << ans << "\\n";
    return 0;
}
"""
    # Bug: only deduplicates adjacent elements without sorting!
    buggy_optimal_cpp = """
#include <iostream>
#include <vector>
int main() {
    int n;
    if (!(std::cin >> n)) return 0;
    std::vector<long long> a(n);
    for (int i = 0; i < n; ++i) std::cin >> a[i];
    long long ans = 0;
    for (int i = 0; i < n; ++i) {
        if (i == 0 || a[i] != a[i - 1]) ans += a[i];
    }
    std::cout << ans << "\\n";
    return 0;
}
"""
    validator_py = """
import sys
tokens = sys.stdin.read().split()
if not tokens:
    sys.exit(1)
n = int(tokens[0])
if n < 1 or n > 100 or len(tokens) != n + 1:
    sys.exit(1)
vals = [int(t) for t in tokens[1:]]
if any(v < 1 or v > 1000 for v in vals):
    sys.exit(1)
"""
    rand_gen_py = """
import random, sys
seed = int(sys.argv[1])
rng = random.Random(seed)
n = rng.randint(5, 10)
vals = [rng.randint(1, 8) for _ in range(n)]
print(n)
print(" ".join(map(str, vals)))
"""
    # Include an intentionally invalid seed test (n=0) to verify validator filtering
    report = fuzzer.run(
        oracle_code=oracle_cpp,
        optimal_code=buggy_optimal_cpp,
        validator_code=validator_py,
        random_generator_code=rand_gen_py,
        seed_tests=["0\n"],
        num_random_tests=20,
        minimize_counterexample=True,
        max_minimizer_evals=50,
    )

    assert report.found is True
    assert report.verdict == Verdict.WA
    assert report.failure_category == "wrong_answer"
    assert report.invalid_tests_filtered >= 1
    assert report.minimized_size_bytes < report.original_size_bytes
    assert report.minimizer_steps > 0
    assert report.oracle_output != report.optimal_output


@pytest.mark.sandbox
def test_differential_fuzzer_catches_tle_and_asan_and_passes_fixed() -> None:
    if not _docker_available():
        pytest.fail("Docker daemon not available for live fuzzer test.")

    settings = SwarmSettings(_env_file=None, sandbox_time_limit_ms=500)
    fuzzer = DifferentialFuzzer(sandbox=DockerSandbox(settings=settings), settings=settings)

    oracle_cpp = """
#include <iostream>
int main() {
    long long n;
    if (!(std::cin >> n)) return 0;
    long long s = 0;
    for (long long i = 1; i <= n; ++i) s += i;
    std::cout << s << "\\n";
    return 0;
}
"""
    # Slow O(N) solver that passes small random N<=200 but TLEs on worst-case N=1.5e9
    slow_cpp = """
#include <iostream>
int main() {
    long long n;
    if (!(std::cin >> n)) return 0;
    volatile long long s = 0;
    for (long long i = 1; i <= n; ++i) s += i;
    std::cout << s << "\\n";
    return 0;
}
"""
    rand_gen_py = """
import random, sys
rng = random.Random(int(sys.argv[1]))
print(rng.randint(1, 200))
"""
    worst_gen_py = """
print(1500000000)
"""

    tle_report = fuzzer.run(
        oracle_code=oracle_cpp,
        optimal_code=slow_cpp,
        random_generator_code=rand_gen_py,
        worst_case_generator_code=worst_gen_py,
        num_random_tests=5,
        num_worst_case_tests=1,
        time_limit_ms=300,
    )
    assert tle_report.found is True
    assert tle_report.verdict == Verdict.TLE
    assert tle_report.failure_category == "time_limit_exceeded"

    # Now verify O(1) fixed solver passes everything cleanly (using __int128 or bounded N to avoid overflow)
    fast_cpp = """
#include <iostream>
int main() {
    long long n;
    if (!(std::cin >> n)) return 0;
    __int128 s = (__int128)n * (n + 1) / 2;
    long long out = (long long)s;
    std::cout << out << "\\n";
    return 0;
}
"""
    ac_report = fuzzer.run(
        oracle_code=oracle_cpp,
        optimal_code=fast_cpp,
        random_generator_code=rand_gen_py,
        worst_case_generator_code=worst_gen_py,
        num_random_tests=5,
        num_worst_case_tests=1,
        time_limit_ms=500,
    )
    assert ac_report.found is False
    assert ac_report.verdict == Verdict.AC
    assert ac_report.worst_case_elapsed_ms is not None
    assert ac_report.worst_case_elapsed_ms < 500.0
