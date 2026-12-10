"""Configuration, strict $0 free-tier model guardrails, rate limiter, and circuit breaker."""

from __future__ import annotations

import asyncio
import random
import re
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from functools import lru_cache
from typing import Any, Literal, TypeVar

from google.genai import types
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

T = TypeVar("T")

DEFAULT_PRIMARY_MODEL = "gemini-3.8-flash"
DEFAULT_FAST_MODEL = "gemini-3.5-flash-lite"

# Explicitly blocked paid-only models and tier tokens for strict $0 guardrail enforcement.
FORBIDDEN_MODEL_TOKENS = frozenset(
    {
        "gemini-4-carbon",
        "gemini-4-argon",
        "pro",
        "ultra",
        "carbon",
        "argon",
        "opus",
        "sonnet",
        "gpt",
        "claude",
    }
)

_ALLOWED_FREE_MODEL_PATTERN = re.compile(
    r"^(?:models/|google/)?gemini-[0-9]+(?:\.[0-9]+)*-flash(?:-lite)?(?:-[a-z0-9._-]+)?$"
)
_TOKEN_SPLIT_PATTERN = re.compile(r"[-_/.:\s]+")


class ModelTier(StrEnum):
    """Supported free-tier model routing classes."""

    PRIMARY = "primary"
    FAST = "fast"


class CircuitState(StrEnum):
    """Circuit breaker operational states."""

    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class RateLimitExceededError(RuntimeError):
    """Raised when a free-tier rate-limit cap (e.g., RPD or max wait) is exhausted."""


class CircuitOpenError(RuntimeError):
    """Raised when the circuit breaker is open and blocks outbound LLM calls."""


def validate_free_tier_model(model_name: str) -> str:
    """Validate that a configured model is strictly a Google AI Studio free-tier Flash model.

    Rejects paid-only models such as ``gemini-4-carbon``, ``gemini-4-argon``, or any
    ``pro`` / ``ultra`` / non-Gemini tier.
    """
    cleaned = model_name.strip()
    if not cleaned:
        raise ValueError("Model name cannot be empty.")

    lowered = cleaned.lower()
    tokens = set(_TOKEN_SPLIT_PATTERN.split(lowered))

    for forbidden in FORBIDDEN_MODEL_TOKENS:
        if forbidden in lowered and (forbidden in tokens or "-" in forbidden):
            raise ValueError(
                f"Paid-tier or disallowed model '{model_name}' violates the $0 free-tier "
                "guardrail. Only Google AI Studio free-tier Gemini Flash / Flash-Lite "
                "models are permitted."
            )

    if not _ALLOWED_FREE_MODEL_PATTERN.match(lowered):
        raise ValueError(
            f"Model '{model_name}' is not recognized as a Google AI Studio free-tier "
            "Gemini Flash model (expected e.g. 'gemini-3.8-flash' or "
            "'gemini-3.5-flash-lite')."
        )

    return cleaned


class SwarmSettings(BaseSettings):
    """Centralized configuration for the Algorithmic Stress-Test Swarm."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    gemini_api_key: str = Field(default="", description="Google AI Studio API key.")
    primary_model: str = Field(
        default=DEFAULT_PRIMARY_MODEL,
        description="Free-tier model for math reduction, optimal solving, and repair.",
    )
    fast_model: str = Field(
        default=DEFAULT_FAST_MODEL,
        description="Free-tier lite model for brute-force oracle and anti-test generation.",
    )

    # Free-tier rate limits
    rpm_limit_primary: int = Field(default=15, ge=1)
    rpm_limit_fast: int = Field(default=30, ge=1)
    rpd_limit_primary: int = Field(default=250, ge=1)
    rpd_limit_fast: int = Field(default=1000, ge=1)
    tpm_limit_primary: int = Field(default=250_000, ge=1)
    tpm_limit_fast: int = Field(default=500_000, ge=1)
    rate_limit_max_wait_seconds: float = Field(default=65.0, ge=0.0)
    rate_limit_jitter_min_seconds: float = Field(default=0.2, ge=0.0)
    rate_limit_jitter_max_seconds: float = Field(default=1.0, ge=0.0)

    # Circuit breaker settings
    circuit_breaker_failure_threshold: int = Field(default=3, ge=1)
    circuit_breaker_reset_seconds: float = Field(default=60.0, ge=0.1)

    # Sandbox settings
    sandbox_image: str = Field(default="stress-swarm-sandbox:latest")
    sandbox_timeout_seconds: float = Field(default=2.0, gt=0.0)
    sandbox_compile_timeout_seconds: float = Field(default=20.0, gt=0.0)
    sandbox_memory_limit: str = Field(default="512m")
    sandbox_cpu_quota_nanos: int = Field(default=1_000_000_000, gt=0)
    sandbox_pids_limit: int = Field(default=64, ge=8)
    sandbox_time_limit_ms: int = Field(default=2000, ge=50)

    # Swarm loop limits
    max_repair_iterations: int = Field(default=3, ge=1, le=5)

    @field_validator("primary_model", "fast_model")
    @classmethod
    def _enforce_free_tier(cls, value: str) -> str:
        return validate_free_tier_model(value)

    def model_for_tier(self, tier: ModelTier | str) -> str:
        """Return configured model name for a given tier."""
        resolved = ModelTier(tier) if isinstance(tier, str) else tier
        return self.primary_model if resolved == ModelTier.PRIMARY else self.fast_model


AgentRole = Literal[
    "math_reducer",
    "optimal_solver",
    "repair_agent",
    "brute_force_oracle",
    "anti_test_generator",
]

_ROLE_TIER_MAP: dict[str, ModelTier] = {
    "math_reducer": ModelTier.PRIMARY,
    "optimal_solver": ModelTier.PRIMARY,
    "repair_agent": ModelTier.PRIMARY,
    "brute_force_oracle": ModelTier.FAST,
    "anti_test_generator": ModelTier.FAST,
}


def get_gemini_retry_options() -> types.HttpRetryOptions:
    """Return exponential-backoff retry configuration for Google AI Studio 429/5xx resilience."""
    return types.HttpRetryOptions(
        initial_delay=2.0,
        exp_base=2.0,
        max_delay=30.0,
        attempts=6,
        http_status_codes=[429, 500, 502, 503, 504],
    )


def get_tier_for_role(role: str) -> ModelTier:
    """Resolve the model tier assigned to an agent role."""
    if role not in _ROLE_TIER_MAP:
        raise ValueError(f"Unknown agent role: '{role}'. Expected one of {sorted(_ROLE_TIER_MAP)}.")
    return _ROLE_TIER_MAP[role]


def get_model_for_role(role: str, settings: SwarmSettings | None = None) -> str:
    """Return the validated free-tier model assigned to a swarm agent role."""
    cfg = settings or get_settings()
    return cfg.model_for_tier(get_tier_for_role(role))


@dataclass
class _TierWindowState:
    """Sliding-window counters for one model tier."""

    rpm_timestamps: deque[float] = field(default_factory=deque)
    rpd_timestamps: deque[float] = field(default_factory=deque)
    tpm_entries: deque[tuple[float, int]] = field(default_factory=deque)
    total_requests: int = 0
    total_tokens: int = 0
    throttled_waits: int = 0
    total_wait_seconds: float = 0.0


class FreeTierRateLimiter:
    """Thread-safe & async-compatible sliding-window RPM/RPD/TPM rate limiter."""

    def __init__(
        self,
        settings: SwarmSettings | None = None,
        *,
        time_fn: Callable[[], float] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
        async_sleep_fn: Callable[[float], Awaitable[None]] | None = None,
        jitter_rng: random.Random | None = None,
    ) -> None:
        self._settings = settings or SwarmSettings()
        self._time_fn = time_fn or time.monotonic
        self._sleep_fn = sleep_fn or time.sleep
        self._async_sleep_fn = async_sleep_fn or asyncio.sleep
        self._jitter_rng = jitter_rng or random.Random()
        self._lock = threading.Lock()
        self._states: dict[ModelTier, _TierWindowState] = {
            ModelTier.PRIMARY: _TierWindowState(),
            ModelTier.FAST: _TierWindowState(),
        }

    def _limits(self, tier: ModelTier) -> tuple[int, int, int]:
        if tier == ModelTier.PRIMARY:
            return (
                self._settings.rpm_limit_primary,
                self._settings.rpd_limit_primary,
                self._settings.tpm_limit_primary,
            )
        return (
            self._settings.rpm_limit_fast,
            self._settings.rpd_limit_fast,
            self._settings.tpm_limit_fast,
        )

    def _prune(self, state: _TierWindowState, now: float) -> None:
        minute_cutoff = now - 60.0
        day_cutoff = now - 86_400.0
        while state.rpm_timestamps and state.rpm_timestamps[0] <= minute_cutoff:
            state.rpm_timestamps.popleft()
        while state.rpd_timestamps and state.rpd_timestamps[0] <= day_cutoff:
            state.rpd_timestamps.popleft()
        while state.tpm_entries and state.tpm_entries[0][0] <= minute_cutoff:
            state.tpm_entries.popleft()

    def _reserve_or_wait_duration(self, tier: ModelTier, estimated_tokens: int) -> float:
        """Reserve quota atomically or return seconds to sleep before retrying."""
        tokens = max(0, estimated_tokens)
        rpm_limit, rpd_limit, tpm_limit = self._limits(tier)

        with self._lock:
            now = self._time_fn()
            state = self._states[tier]
            self._prune(state, now)

            if len(state.rpd_timestamps) >= rpd_limit:
                raise RateLimitExceededError(
                    f"Daily RPD quota exhausted for {tier.value} tier ({rpd_limit}/day)."
                )

            if tokens > tpm_limit:
                raise RateLimitExceededError(
                    f"Single request estimated_tokens={tokens} exceeds TPM limit={tpm_limit} "
                    f"for {tier.value} tier."
                )

            wait_seconds = 0.0
            if len(state.rpm_timestamps) >= rpm_limit:
                wait_seconds = max(wait_seconds, (state.rpm_timestamps[0] + 60.0) - now)

            current_tpm = sum(entry_tokens for _, entry_tokens in state.tpm_entries)
            if tokens > 0 and (current_tpm + tokens) > tpm_limit and state.tpm_entries:
                needed = (current_tpm + tokens) - tpm_limit
                freed = 0
                for ts, entry_tokens in state.tpm_entries:
                    freed += entry_tokens
                    if freed >= needed:
                        wait_seconds = max(wait_seconds, (ts + 60.0) - now)
                        break

            if wait_seconds <= 0.0:
                state.rpm_timestamps.append(now)
                state.rpd_timestamps.append(now)
                if tokens > 0:
                    state.tpm_entries.append((now, tokens))
                state.total_requests += 1
                state.total_tokens += tokens
                return 0.0

            return wait_seconds

    def acquire(self, tier: ModelTier | str, estimated_tokens: int = 0) -> float:
        """Block until free-tier quota allows the request; returns total wait seconds."""
        resolved = ModelTier(tier) if isinstance(tier, str) else tier
        waited_total = 0.0
        while True:
            wait_for = self._reserve_or_wait_duration(resolved, estimated_tokens)
            if wait_for <= 0.0:
                return waited_total
            if waited_total + wait_for > self._settings.rate_limit_max_wait_seconds:
                raise RateLimitExceededError(
                    f"Rate-limit wait ({waited_total + wait_for:.2f}s) exceeds "
                    f"rate_limit_max_wait_seconds={self._settings.rate_limit_max_wait_seconds}s "
                    f"for {resolved.value} tier."
                )
            with self._lock:
                state = self._states[resolved]
                state.throttled_waits += 1
                state.total_wait_seconds += wait_for
            self._sleep_fn(wait_for)
            waited_total += wait_for

    async def aacquire(
        self,
        tier: ModelTier | str,
        estimated_tokens: int = 0,
        *,
        jitter_range: tuple[float, float] | None = None,
    ) -> float:
        """Async version of ``acquire`` with optional pre-acquire jitter to prevent bursts."""
        resolved = ModelTier(tier) if isinstance(tier, str) else tier
        waited_total = 0.0
        if jitter_range is not None:
            low = max(0.0, float(jitter_range[0]))
            high = max(low, float(jitter_range[1]))
            if high > 0.0:
                jitter = self._jitter_rng.uniform(low, high)
                if jitter > 0.0:
                    await self._async_sleep_fn(jitter)
                    waited_total += jitter

        while True:
            wait_for = self._reserve_or_wait_duration(resolved, estimated_tokens)
            if wait_for <= 0.0:
                return waited_total
            if waited_total + wait_for > self._settings.rate_limit_max_wait_seconds:
                raise RateLimitExceededError(
                    f"Rate-limit wait ({waited_total + wait_for:.2f}s) exceeds "
                    f"rate_limit_max_wait_seconds={self._settings.rate_limit_max_wait_seconds}s "
                    f"for {resolved.value} tier."
                )
            with self._lock:
                state = self._states[resolved]
                state.throttled_waits += 1
                state.total_wait_seconds += wait_for
            await self._async_sleep_fn(wait_for)
            waited_total += wait_for

    def snapshot(self) -> dict[str, Any]:
        """Return telemetry counters across tiers (zero-cost enforced)."""
        with self._lock:
            now = self._time_fn()
            result: dict[str, Any] = {"estimated_cost_usd": 0.0, "tiers": {}}
            for tier, state in self._states.items():
                self._prune(state, now)
                rpm_limit, rpd_limit, tpm_limit = self._limits(tier)
                result["tiers"][tier.value] = {
                    "model": self._settings.model_for_tier(tier),
                    "total_requests": state.total_requests,
                    "total_estimated_tokens": state.total_tokens,
                    "throttled_waits": state.throttled_waits,
                    "total_wait_seconds": round(state.total_wait_seconds, 3),
                    "current_rpm_used": len(state.rpm_timestamps),
                    "rpm_limit": rpm_limit,
                    "current_rpd_used": len(state.rpd_timestamps),
                    "rpd_limit": rpd_limit,
                    "current_tpm_used": sum(t for _, t in state.tpm_entries),
                    "tpm_limit": tpm_limit,
                }
            return result


class CircuitBreaker:
    """Circuit breaker protecting outbound Gemini free-tier API calls."""

    def __init__(
        self,
        failure_threshold: int = 3,
        reset_timeout_seconds: float = 60.0,
        *,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        if failure_threshold < 1:
            raise ValueError("failure_threshold must be >= 1")
        if reset_timeout_seconds <= 0:
            raise ValueError("reset_timeout_seconds must be > 0")
        self._failure_threshold = failure_threshold
        self._reset_timeout_seconds = reset_timeout_seconds
        self._time_fn = time_fn or time.monotonic
        self._lock = threading.Lock()
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._opened_at: float | None = None
        self._half_open_probe_in_flight = False
        self._last_error: str = ""
        self._trip_count = 0

    @property
    def state(self) -> CircuitState:
        with self._lock:
            self._maybe_transition_to_half_open(self._time_fn())
            return self._state

    @property
    def consecutive_failures(self) -> int:
        with self._lock:
            return self._consecutive_failures

    @property
    def trip_count(self) -> int:
        with self._lock:
            return self._trip_count

    def _maybe_transition_to_half_open(self, now: float) -> None:
        if (
            self._state == CircuitState.OPEN
            and self._opened_at is not None
            and (now - self._opened_at) >= self._reset_timeout_seconds
        ):
            self._state = CircuitState.HALF_OPEN
            self._half_open_probe_in_flight = False

    def allow_request(self) -> bool:
        """Check whether a call is permitted under the current breaker state."""
        with self._lock:
            now = self._time_fn()
            self._maybe_transition_to_half_open(now)
            if self._state == CircuitState.CLOSED:
                return True
            if self._state == CircuitState.HALF_OPEN and not self._half_open_probe_in_flight:
                self._half_open_probe_in_flight = True
                return True
            return False

    def record_success(self) -> None:
        """Reset failure counters and close the circuit."""
        with self._lock:
            self._state = CircuitState.CLOSED
            self._consecutive_failures = 0
            self._opened_at = None
            self._half_open_probe_in_flight = False
            self._last_error = ""

    def record_failure(self, reason: str = "") -> None:
        """Record a call failure and open the circuit once threshold is reached."""
        with self._lock:
            now = self._time_fn()
            self._last_error = reason
            if self._state == CircuitState.HALF_OPEN:
                self._state = CircuitState.OPEN
                self._opened_at = now
                self._half_open_probe_in_flight = False
                self._consecutive_failures = self._failure_threshold
                self._trip_count += 1
                return

            self._consecutive_failures += 1
            if self._consecutive_failures >= self._failure_threshold:
                self._state = CircuitState.OPEN
                self._opened_at = now
                self._trip_count += 1

    def execute(self, fn: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        """Execute a synchronous callable guarded by the circuit breaker."""
        if not self.allow_request():
            raise CircuitOpenError(
                f"Circuit breaker is OPEN (trips={self._trip_count}, last_error={self._last_error!r})."
            )
        try:
            result = fn(*args, **kwargs)
        except Exception as exc:
            self.record_failure(str(exc))
            raise
        self.record_success()
        return result

    async def aexecute(self, fn: Callable[..., Awaitable[T]], *args: Any, **kwargs: Any) -> T:
        """Execute an async callable guarded by the circuit breaker."""
        if not self.allow_request():
            raise CircuitOpenError(
                f"Circuit breaker is OPEN (trips={self._trip_count}, last_error={self._last_error!r})."
            )
        try:
            result = await fn(*args, **kwargs)
        except Exception as exc:
            self.record_failure(str(exc))
            raise
        self.record_success()
        return result

    def snapshot(self) -> dict[str, Any]:
        """Return diagnostic state for telemetry output."""
        with self._lock:
            self._maybe_transition_to_half_open(self._time_fn())
            return {
                "state": self._state.value,
                "consecutive_failures": self._consecutive_failures,
                "failure_threshold": self._failure_threshold,
                "trip_count": self._trip_count,
                "last_error": self._last_error,
            }


@lru_cache(maxsize=1)
def get_settings() -> SwarmSettings:
    """Return cached singleton SwarmSettings instance."""
    return SwarmSettings()
