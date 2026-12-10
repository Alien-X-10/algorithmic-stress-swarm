"""Google ADK agent builders, free-tier guarded Gemini wrapper, callbacks, and state helpers."""

from __future__ import annotations

import asyncio
import contextvars
import json
from collections.abc import AsyncGenerator, Awaitable, Callable
from typing import Any

import httpx
from google.adk.agents.callback_context import CallbackContext
from google.adk.models.base_llm import BaseLlm
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import ConfigDict, PrivateAttr

from stress_swarm.config import (
    CircuitBreaker,
    CircuitOpenError,
    FreeTierRateLimiter,
    ModelTier,
    SwarmSettings,
    get_gemini_retry_options,
    get_model_for_role,
    get_settings,
    get_tier_for_role,
    validate_free_tier_model,
)

# Tracks whether before_model_callback already acquired the rate limiter in this async task.
_CALLBACK_RATE_LIMITED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_callback_rate_limited",
    default=False,
)


def estimate_request_tokens(llm_request: LlmRequest) -> int:
    """Estimate prompt token count conservatively for free-tier TPM pacing."""
    try:
        text_len = len(llm_request.model_dump_json())
    except Exception:
        text_len = 1200
    return max(250, text_len // 4)


class GuardedGemini(Gemini):
    """Google ADK ``Gemini`` wrapper enforcing $0 guardrails, HTTP retries, rate limits, and breaker."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    _tier: ModelTier = PrivateAttr()
    _rate_limiter: FreeTierRateLimiter = PrivateAttr()
    _circuit_breaker: CircuitBreaker = PrivateAttr()
    _transport_retries: int = PrivateAttr(default=3)
    _transport_retry_base_delay: float = PrivateAttr(default=1.5)

    def __init__(
        self,
        *,
        model: str,
        tier: ModelTier,
        rate_limiter: FreeTierRateLimiter,
        circuit_breaker: CircuitBreaker,
        api_key: str = "",
        retry_options: types.HttpRetryOptions | None = None,
        transport_retries: int = 3,
        transport_retry_base_delay: float = 1.5,
        **kwargs: Any,
    ) -> None:
        validated_model = validate_free_tier_model(model)
        resolved_retry = retry_options or get_gemini_retry_options()
        client_kwargs = dict(kwargs.pop("client_kwargs", {}) or {})
        if api_key and "api_key" not in client_kwargs:
            client_kwargs["api_key"] = api_key
        super().__init__(
            model=validated_model,
            retry_options=resolved_retry,
            client_kwargs=client_kwargs or None,
            **kwargs,
        )
        self._tier = tier
        self._rate_limiter = rate_limiter
        self._circuit_breaker = circuit_breaker
        self._transport_retries = max(0, transport_retries)
        self._transport_retry_base_delay = max(0.0, transport_retry_base_delay)

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        validate_free_tier_model(llm_request.model or self.model)
        if not self._circuit_breaker.allow_request():
            raise CircuitOpenError(
                f"Circuit breaker OPEN before calling model '{self.model}'."
            )

        already_acquired = _CALLBACK_RATE_LIMITED.get(False)
        token = _CALLBACK_RATE_LIMITED.set(False)
        try:
            if not already_acquired:
                est_tokens = estimate_request_tokens(llm_request)
                await self._rate_limiter.aacquire(self._tier, estimated_tokens=est_tokens)

            for attempt in range(self._transport_retries + 1):
                yielded_any = False
                try:
                    async for response in super().generate_content_async(
                        llm_request, stream=stream
                    ):
                        yielded_any = True
                        yield response
                    break
                except (httpx.TransportError, ConnectionError, TimeoutError):
                    if yielded_any or attempt >= self._transport_retries:
                        raise
                    delay = min(10.0, self._transport_retry_base_delay * (2**attempt))
                    if delay > 0.0:
                        await asyncio.sleep(delay)
        except Exception as exc:
            self._circuit_breaker.record_failure(str(exc))
            raise
        else:
            self._circuit_breaker.record_success()
        finally:
            _CALLBACK_RATE_LIMITED.reset(token)


def make_guarded_model(
    role: str,
    *,
    settings: SwarmSettings | None = None,
    rate_limiter: FreeTierRateLimiter | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    retry_options: types.HttpRetryOptions | None = None,
    override_llm: BaseLlm | None = None,
) -> BaseLlm:
    """Create or inject a validated free-tier ``Gemini`` model configured with HTTP retries."""
    if override_llm is not None:
        return override_llm
    cfg = settings or get_settings()
    tier = get_tier_for_role(role)
    model_name = get_model_for_role(role, cfg)
    limiter = rate_limiter or FreeTierRateLimiter(cfg)
    breaker = circuit_breaker or CircuitBreaker(
        failure_threshold=cfg.circuit_breaker_failure_threshold,
        reset_timeout_seconds=cfg.circuit_breaker_reset_seconds,
    )
    return GuardedGemini(
        model=model_name,
        tier=tier,
        rate_limiter=limiter,
        circuit_breaker=breaker,
        api_key=cfg.gemini_api_key,
        retry_options=retry_options or get_gemini_retry_options(),
    )


def make_rate_limit_before_model_callback(
    role: str,
    *,
    settings: SwarmSettings | None = None,
    rate_limiter: FreeTierRateLimiter | None = None,
    circuit_breaker: CircuitBreaker | None = None,
) -> Callable[[CallbackContext, LlmRequest], Awaitable[LlmResponse | None]]:
    """Build an ADK ``before_model_callback`` acquiring the rate limiter with 0.2s-1.0s jitter."""
    cfg = settings or get_settings()
    tier = get_tier_for_role(role)
    limiter = rate_limiter or FreeTierRateLimiter(cfg)
    breaker = circuit_breaker or CircuitBreaker(
        failure_threshold=cfg.circuit_breaker_failure_threshold,
        reset_timeout_seconds=cfg.circuit_breaker_reset_seconds,
    )
    jitter_bounds = (cfg.rate_limit_jitter_min_seconds, cfg.rate_limit_jitter_max_seconds)

    async def _before_model_callback(
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        del callback_context  # unused, required by ADK callback contract
        if not breaker.allow_request():
            raise CircuitOpenError(
                f"Circuit breaker OPEN before calling model tier '{tier.value}'."
            )
        est_tokens = estimate_request_tokens(llm_request)
        await limiter.aacquire(
            tier,
            estimated_tokens=est_tokens,
            jitter_range=jitter_bounds,
        )
        _CALLBACK_RATE_LIMITED.set(True)
        return None

    return _before_model_callback


def format_state_block(value: Any) -> str:
    """Render a Pydantic model, dict, or string cleanly for prompt injection."""
    if value is None:
        return "None"
    if isinstance(value, str):
        return value
    if hasattr(value, "model_dump"):
        return json.dumps(value.model_dump(), indent=2)
    return json.dumps(value, indent=2, default=str)


def extract_user_problem(user_content: Any, state: Any) -> str:
    """Extract the original problem prompt from state or ADK ``user_content``."""
    if state is not None and state.get("problem_statement"):
        return str(state.get("problem_statement"))
    if user_content is not None and getattr(user_content, "parts", None):
        texts = [
            getattr(part, "text", "")
            for part in user_content.parts
            if getattr(part, "text", None)
        ]
        if texts:
            return "\n".join(texts)
    return ""


from stress_swarm.agents.math_reducer import build_math_reducer_agent  # noqa: E402
from stress_swarm.agents.repair_loop import (  # noqa: E402
    DifferentialStressTool,
    StressVerifierAgent,
    build_repair_agent,
    build_repair_loop,
    run_differential_stress_test,
)
from stress_swarm.agents.synthesis_squad import build_synthesis_squad  # noqa: E402

__all__ = [
    "DifferentialStressTool",
    "GuardedGemini",
    "StressVerifierAgent",
    "build_math_reducer_agent",
    "build_repair_agent",
    "build_repair_loop",
    "build_synthesis_squad",
    "estimate_request_tokens",
    "extract_user_problem",
    "format_state_block",
    "make_guarded_model",
    "make_rate_limit_before_model_callback",
    "run_differential_stress_test",
]
