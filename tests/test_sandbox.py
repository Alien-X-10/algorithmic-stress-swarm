"""Unit and live-container tests for the hardened Docker sandbox (M2)."""

from __future__ import annotations

import docker
import pytest

from stress_swarm.config import SwarmSettings
from stress_swarm.sandbox.runner import DockerSandbox, classify_execution
from stress_swarm.sanitize import strip_code_fences
from stress_swarm.schemas import Verdict


def _docker_available() -> bool:
    try:
        client = docker.from_env()
        client.ping()
        return True
    except Exception:
        return False


def test_classify_execution_verdicts() -> None:
    ac = classify_execution(
        exit_code=0,
        stdout="42\n",
        stderr="",
        elapsed_ms=4.2,
        timed_out=False,
        profile="o2",
    )
    assert ac.verdict == Verdict.AC
    assert ac.ok is True

    tle = classify_execution(
        exit_code=124,
        stdout="",
        stderr="",
        elapsed_ms=2001.0,
        timed_out=True,
        profile="o2",
    )
    assert tle.verdict == Verdict.TLE
    assert tle.timed_out is True
    assert tle.ok is False

    asan = classify_execution(
        exit_code=77,
        stdout="",
        stderr="==1==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x123\nSUMMARY: AddressSanitizer: heap-buffer-overflow",
        elapsed_ms=11.0,
        timed_out=False,
        profile="sanitizer",
    )
    assert asan.verdict == Verdict.ASAN_UBSAN
    assert asan.sanitizer_triggered is True
    assert "AddressSanitizer" in asan.sanitizer_summary

    ubsan = classify_execution(
        exit_code=78,
        stdout="",
        stderr="main.cpp:5:12: runtime error: signed integer overflow: 2147483647 + 1 cannot be represented in type 'int'",
        elapsed_ms=8.0,
        timed_out=False,
        profile="sanitizer",
    )
    assert ubsan.verdict == Verdict.ASAN_UBSAN
    assert ubsan.sanitizer_triggered is True

    mle = classify_execution(
        exit_code=137,
        stdout="",
        stderr="",
        elapsed_ms=50.0,
        timed_out=False,
        profile="o2",
    )
    assert mle.verdict == Verdict.MLE

    re_res = classify_execution(
        exit_code=1,
        stdout="",
        stderr="uncaught exception",
        elapsed_ms=2.0,
        timed_out=False,
        profile="o2",
    )
    assert re_res.verdict == Verdict.RE


@pytest.mark.sandbox
def test_live_docker_sandbox_isolation_and_compilers() -> None:
    if not _docker_available():
        pytest.fail("Docker daemon is not running; cannot validate live sandbox security.")

    settings = SwarmSettings(_env_file=None, sandbox_time_limit_ms=2000)
    sandbox = DockerSandbox(settings=settings)
    sandbox.ensure_image()

    # 1. Verify non-root user, read-only rootfs, and network disabled
    isolation_py = """
import os, socket, sys
uid = os.getuid()
ro_blocked = False
try:
    with open("/etc/evil_write_test", "w") as f:
        f.write("x")
except OSError:
    ro_blocked = True

net_blocked = False
try:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.settimeout(1.0)
    s.connect(("1.1.1.1", 80))
except OSError:
    net_blocked = True

print(f"{uid}|{ro_blocked}|{net_blocked}|{sys.version_info.major}.{sys.version_info.minor}")
"""
    iso_res = sandbox.run_python(isolation_py)
    assert iso_res.ok, f"Isolation script failed: {iso_res.stderr}"
    uid_str, ro_str, net_str, py_ver = iso_res.stdout.strip().split("|")
    assert uid_str == "10001"
    assert ro_str == "True"
    assert net_str == "True"
    assert py_ver == "3.12"

    # 2. Valid C++20 dual compilation (sanitizer + O2) with markdown fences stripped
    valid_cpp = """```cpp
#include <iostream>
#include <ranges>
#include <vector>
int main() {
    int n;
    if (!(std::cin >> n)) return 0;
    long long s = 0;
    for (int i = 0; i < n; ++i) {
        long long x;
        std::cin >> x;
        s += x;
    }
    std::cout << s << "\\n";
    return 0;
}
```"""
    with sandbox.session() as sess:
        (asan_bin, asan_comp), (o2_bin, o2_comp) = sess.compile_cpp_dual("sum", valid_cpp)
        assert asan_comp.ok, asan_comp.stderr
        assert o2_comp.ok, o2_comp.stderr
        run_asan = sess.run_binary(asan_bin, stdin_data="3\n10 20 30\n", profile="sanitizer")
        run_o2 = sess.run_binary(o2_bin, stdin_data="3\n10 20 30\n", profile="o2")
        assert run_asan.ok and run_asan.stdout.strip() == "60"
        assert run_o2.ok and run_o2.stdout.strip() == "60"

    # 3. ASan catches out-of-bounds vector/array read
    oob_cpp = """
#include <iostream>
#include <vector>
int main() {
    std::vector<int> v(3, 7);
    volatile int x = v[5];
    std::cout << x << "\\n";
    return 0;
}
"""
    oob_res = sandbox.compile_and_run_cpp(oob_cpp, profile="sanitizer")
    assert oob_res.verdict == Verdict.ASAN_UBSAN
    assert oob_res.sanitizer_triggered is True

    # 4. UBSan catches signed integer overflow
    ub_cpp = """
#include <climits>
#include <iostream>
int main() {
    volatile int x = INT_MAX;
    volatile int y = x + 1;
    std::cout << y << "\\n";
    return 0;
}
"""
    ub_res = sandbox.compile_and_run_cpp(ub_cpp, profile="sanitizer")
    assert ub_res.verdict == Verdict.ASAN_UBSAN
    assert ub_res.sanitizer_triggered is True

    # 5. TLE catches infinite loop cleanly
    tle_cpp = """
int main() {
    volatile unsigned long long x = 0;
    while (true) { ++x; }
    return 0;
}
"""
    tle_res = sandbox.compile_and_run_cpp(tle_cpp, profile="o2", timeout_ms=400)
    assert tle_res.verdict == Verdict.TLE
    assert tle_res.timed_out is True

    # 6. Compilation Error returns Verdict.CE
    bad_cpp = "int main() { this_is_not_valid_cpp }"
    ce_res = sandbox.compile_and_run_cpp(bad_cpp, profile="o2")
    assert ce_res.verdict == Verdict.CE


def test_sanitize_preserves_cpp_angle_brackets_and_templates() -> None:
    raw = """Here is the solution:
```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    vector<long long> nums = {3, 1, 2};
    vector<pair<long long, int>> indexed;
    for (int i = 0; i < static_cast<int>(nums.size()); ++i) {
        if (nums[i] >= 1 && nums[i] <= 10) {
            indexed.emplace_back(nums[i], i);
        }
    }
    sort(indexed.begin(), indexed.end());
    cout << indexed[0].first << " " << indexed[0].second << "\\n";
    return 0;
}
```
Hope this helps!"""
    cleaned = strip_code_fences(raw, preferred_language="cpp")
    assert "#include <bits/stdc++.h>" in cleaned
    assert "vector<long long>" in cleaned
    assert "vector<pair<long long, int>>" in cleaned
    assert "static_cast<int>" in cleaned
    assert "<< indexed[0].first <<" in cleaned


@pytest.mark.sandbox
def test_bits_stdc_and_vector_long_long_compile_and_run_in_sandbox() -> None:
    if not _docker_available():
        pytest.fail("Docker daemon is not running; cannot validate C++ header compilation.")

    cpp_code = """```cpp
#include <bits/stdc++.h>
using namespace std;

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int n;
    if (!(cin >> n)) return 0;
    vector<long long> a(n);
    for (int i = 0; i < n; ++i) cin >> a[i];
    sort(a.begin(), a.end());
    vector<pair<long long, long long>> pairs;
    pairs.reserve(n);
    long long pref = 0;
    for (long long x : a) {
        pref += x;
        pairs.emplace_back(x, pref);
    }
    cout << pairs.back().first << " " << pairs.back().second << "\\n";
    return 0;
}
```"""
    stripped = strip_code_fences(cpp_code, preferred_language="cpp")
    assert "#include <bits/stdc++.h>" in stripped
    assert "vector<long long>" in stripped
    assert "vector<pair<long long, long long>>" in stripped

    settings = SwarmSettings(_env_file=None, sandbox_time_limit_ms=2000)
    sandbox = DockerSandbox(settings=settings)
    with sandbox.session() as sess:
        (asan_bin, asan_comp), (o2_bin, o2_comp) = sess.compile_cpp_dual("bits_test", cpp_code)
        assert asan_comp.ok, f"ASan/UBSan compile failed: {asan_comp.stderr}"
        assert o2_comp.ok, f"O2 compile failed: {o2_comp.stderr}"

        run_asan = sess.run_binary(
            asan_bin,
            stdin_data="4\n100000000000 5 20 10\n",
            profile="sanitizer",
        )
        run_o2 = sess.run_binary(
            o2_bin,
            stdin_data="4\n100000000000 5 20 10\n",
            profile="o2",
        )
        assert run_asan.ok and run_asan.stdout.strip() == "100000000000 100000000035"
        assert run_o2.ok and run_o2.stdout.strip() == "100000000000 100000000035"
