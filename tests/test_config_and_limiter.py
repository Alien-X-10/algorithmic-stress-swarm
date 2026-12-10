"""Unit tests for M1: config, free-tier guardrails, rate limiter, circuit breaker, schemas, and sanitizer."""

from __future__ import annotations

import asyncio
import random

import pytest
from pydantic import ValidationError

from stress_swarm.config import (
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
    FreeTierRateLimiter,
    ModelTier,
    RateLimitExceededError,
    SwarmSettings,
    get_gemini_retry_options,
    get_model_for_role,
    validate_free_tier_model,
)
from stress_swarm.sanitize import strip_code_fences
from stress_swarm.schemas import (
    CounterexampleReport,
    ExecutionResult,
    MathAnalysis,
    Verdict,
)


class FakeClock:
    """Deterministic monotonic clock and sleeper for instant rate-limiter/breaker tests."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.slept: list[float] = []

    def time(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds

    def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.now += seconds

    async def async_sleep(self, seconds: float) -> None:
        self.sleep(seconds)


def test_default_models_strictly_free_tier() -> None:
    settings = SwarmSettings(_env_file=None)
    assert settings.primary_model == "gemini-3.8-flash"
    assert settings.fast_model == "gemini-3.5-flash-lite"
    assert get_model_for_role("math_reducer", settings) == "gemini-3.8-flash"
    assert get_model_for_role("optimal_solver", settings) == "gemini-3.8-flash"
    assert get_model_for_role("repair_agent", settings) == "gemini-3.8-flash"
    assert get_model_for_role("brute_force_oracle", settings) == "gemini-3.5-flash-lite"
    assert get_model_for_role("anti_test_generator", settings) == "gemini-3.5-flash-lite"


def test_env_override_free_tier_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PRIMARY_MODEL", "gemini-2.5-flash")
    monkeypatch.setenv("FAST_MODEL", "gemini-2.5-flash-lite")
    settings = SwarmSettings(_env_file=None)
    assert settings.primary_model == "gemini-2.5-flash"
    assert settings.fast_model == "gemini-2.5-flash-lite"


@pytest.mark.parametrize(
    "bad_model",
    [
        "gemini-4-carbon",
        "gemini-4-argon",
        "gemini-2.5-pro",
        "gemini-3.5-pro-preview",
        "gemini-ultra",
        "gpt-4o",
        "claude-3-5-sonnet",
        "",
    ],
)
def test_paid_models_rejected_by_guardrail(bad_model: str) -> None:
    with pytest.raises(ValueError):
        validate_free_tier_model(bad_model)

    with pytest.raises(ValidationError):
        SwarmSettings(_env_file=None, primary_model=bad_model)

    with pytest.raises(ValidationError):
        SwarmSettings(_env_file=None, fast_model=bad_model)


def test_rate_limiter_rpm_pacing_and_telemetry() -> None:
    clock = FakeClock()
    settings = SwarmSettings(
        _env_file=None,
        rpm_limit_primary=2,
        rpd_limit_primary=10,
        tpm_limit_primary=10_000,
    )
    limiter = FreeTierRateLimiter(
        settings,
        time_fn=clock.time,
        sleep_fn=clock.sleep,
        async_sleep_fn=clock.async_sleep,
    )

    assert limiter.acquire(ModelTier.PRIMARY, estimated_tokens=500) == 0.0
    clock.advance(10.0)
    assert limiter.acquire(ModelTier.PRIMARY, estimated_tokens=500) == 0.0

    # Third request within 60s window must sleep ~50s until oldest request expires
    waited = limiter.acquire(ModelTier.PRIMARY, estimated_tokens=500)
    assert waited == pytest.approx(50.0)
    assert clock.slept == [pytest.approx(50.0)]

    snap = limiter.snapshot()
    assert snap["estimated_cost_usd"] == 0.0
    primary_snap = snap["tiers"]["primary"]
    assert primary_snap["total_requests"] == 3
    assert primary_snap["total_estimated_tokens"] == 1500
    assert primary_snap["throttled_waits"] == 1


def test_rate_limiter_async_and_rpd_exhaustion() -> None:
    clock = FakeClock()
    settings = SwarmSettings(
        _env_file=None,
        rpm_limit_fast=10,
        rpd_limit_fast=2,
        tpm_limit_fast=10_000,
    )
    limiter = FreeTierRateLimiter(
        settings,
        time_fn=clock.time,
        sleep_fn=clock.sleep,
        async_sleep_fn=clock.async_sleep,
    )

    async def run() -> None:
        await limiter.aacquire(ModelTier.FAST, estimated_tokens=100)
        await limiter.aacquire(ModelTier.FAST, estimated_tokens=100)
        with pytest.raises(RateLimitExceededError):
            await limiter.aacquire(ModelTier.FAST, estimated_tokens=100)

    asyncio.run(run())


def test_rate_limiter_tpm_pacing() -> None:
    clock = FakeClock()
    settings = SwarmSettings(
        _env_file=None,
        rpm_limit_primary=10,
        rpd_limit_primary=100,
        tpm_limit_primary=1000,
    )
    limiter = FreeTierRateLimiter(
        settings,
        time_fn=clock.time,
        sleep_fn=clock.sleep,
        async_sleep_fn=clock.async_sleep,
    )
    assert limiter.acquire(ModelTier.PRIMARY, estimated_tokens=700) == 0.0
    clock.advance(5.0)
    waited = limiter.acquire(ModelTier.PRIMARY, estimated_tokens=400)
    assert waited == pytest.approx(55.0)


def test_rate_limiter_aacquire_jitter_and_retry_options() -> None:
    opts = get_gemini_retry_options()
    assert opts.initial_delay == 2.0
    assert opts.exp_base == 2.0
    assert opts.max_delay == 30.0
    assert opts.attempts == 6
    assert opts.http_status_codes == [429, 500, 502, 503, 504]

    clock = FakeClock()
    settings = SwarmSettings(_env_file=None, rpm_limit_fast=10, rpd_limit_fast=100)
    limiter = FreeTierRateLimiter(
        settings,
        time_fn=clock.time,
        sleep_fn=clock.sleep,
        async_sleep_fn=clock.async_sleep,
        jitter_rng=random.Random(42),
    )

    async def run() -> list[float]:
        return [
            await limiter.aacquire(ModelTier.FAST, estimated_tokens=100, jitter_range=(0.2, 1.0))
            for _ in range(3)
        ]

    waits = asyncio.run(run())
    assert len(waits) == 3
    assert all(0.2 <= w <= 1.0 for w in waits)
    assert len(set(waits)) == 3  # distinct staggered jitter intervals
    assert clock.slept == pytest.approx(waits)


def test_circuit_breaker_transitions() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(
        failure_threshold=2,
        reset_timeout_seconds=30.0,
        time_fn=clock.time,
    )

    assert breaker.state == CircuitState.CLOSED

    def boom() -> None:
        raise RuntimeError("429 RESOURCE_EXHAUSTED")

    with pytest.raises(RuntimeError):
        breaker.execute(boom)
    assert breaker.state == CircuitState.CLOSED
    assert breaker.consecutive_failures == 1

    with pytest.raises(RuntimeError):
        breaker.execute(boom)
    assert breaker.state == CircuitState.OPEN
    assert breaker.trip_count == 1

    with pytest.raises(CircuitOpenError):
        breaker.execute(lambda: "should_not_run")

    # Advance past reset timeout -> HALF_OPEN -> probe succeeds -> CLOSED
    clock.advance(31.0)
    assert breaker.state == CircuitState.HALF_OPEN
    assert breaker.execute(lambda: "recovered") == "recovered"
    assert breaker.state == CircuitState.CLOSED
    assert breaker.consecutive_failures == 0


def test_schemas_and_computed_fields() -> None:
    analysis = MathAnalysis(
        problem_summary="Count pairs with sum K",
        input_constraints=["1 <= N <= 2e5"],
        invariants=["Order of elements does not change pair multiset"],
        recurrences_or_observations=["Frequency map lookup for K - x"],
        target_time_complexity="O(N)",
        edge_case_catalog=["K = 2*x with single element", "negative values"],
        algorithmic_strategy="Hash map frequency count",
        brute_force_strategy="Nested double loop O(N^2)",
    )
    assert analysis.target_space_complexity == "O(N)"

    exec_res = ExecutionResult(verdict=Verdict.AC, exit_code=0, stdout="42\n", elapsed_ms=12.5)
    assert exec_res.ok is True

    ce_report = CounterexampleReport(
        found=True,
        verdict=Verdict.WA,
        failure_category="wrong_answer",
        original_input="5\n1 2 3 4 5\n",
        minimized_input="2\n1 1\n",
        oracle_output="1",
        optimal_output="0",
    )
    assert ce_report.original_size_bytes > ce_report.minimized_size_bytes
    assert ce_report.reduction_ratio == pytest.approx(0.5)


@pytest.mark.parametrize(
    ("raw", "lang", "expected"),
    [
        ("```cpp\r\nint main() { return 0; }\r\n```", "cpp", "int main() { return 0; }"),
        (
            "Here is the optimal solution:\n```c++\n#include <iostream>\nint main(){}\n```\nHope this helps!",
            "cpp",
            "#include <iostream>\nint main(){}",
        ),
        (
            "Short snippet:\n```text\nhello\n```\nFull solver:\n```python\nprint(1 + 2)\n```",
            "python",
            "print(1 + 2)",
        ),
        ("```python\ndef f():\n    return 1", "python", "def f():\n    return 1"),
        ("\ufeff  int x = 1;  \n", "cpp", "int x = 1;"),
        ("", None, ""),
    ],
)
def test_strip_code_fences(raw: str, lang: str | None, expected: str) -> None:
    assert strip_code_fences(raw, preferred_language=lang) == expected
