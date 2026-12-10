"""Google ADK agent builders, free-tier guarded LLM wrapper, and state helpers."""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.models.base_llm import BaseLlm
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from pydantic import ConfigDict, PrivateAttr

from stress_swarm.config import (
    CircuitBreaker,
    CircuitOpenError,
    FreeTierRateLimiter,
    ModelTier,
    SwarmSettings,
    get_model_for_role,
    get_settings,
    get_tier_for_role,
    validate_free_tier_model,
)


class GuardedGemini(Gemini):
    """Google ADK ``Gemini`` wrapper enforcing $0 free-tier guardrails, rate limits, and circuit breaker."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    _tier: ModelTier = PrivateAttr()
    _rate_limiter: FreeTierRateLimiter = PrivateAttr()
    _circuit_breaker: CircuitBreaker = PrivateAttr()

    def __init__(
        self,
        *,
        model: str,
        tier: ModelTier,
        rate_limiter: FreeTierRateLimiter,
        circuit_breaker: CircuitBreaker,
        api_key: str = "",
        **kwargs: Any,
    ) -> None:
        validated_model = validate_free_tier_model(model)
        client_kwargs = dict(kwargs.pop("client_kwargs", {}) or {})
        if api_key and "api_key" not in client_kwargs:
            client_kwargs["api_key"] = api_key
        super().__init__(
            model=validated_model,
            client_kwargs=client_kwargs or None,
            **kwargs,
        )
        self._tier = tier
        self._rate_limiter = rate_limiter
        self._circuit_breaker = circuit_breaker

    @staticmethod
    def _estimate_tokens(llm_request: LlmRequest) -> int:
        try:
            text_len = len(llm_request.model_dump_json())
        except Exception:
            text_len = 1200
        return max(250, text_len // 4)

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

        est_tokens = self._estimate_tokens(llm_request)
        await self._rate_limiter.aacquire(self._tier, estimated_tokens=est_tokens)

        try:
            async for response in super().generate_content_async(llm_request, stream=stream):
                yield response
        except Exception as exc:
            self._circuit_breaker.record_failure(str(exc))
            raise
        else:
            self._circuit_breaker.record_success()


def make_guarded_model(
    role: str,
    *,
    settings: SwarmSettings | None = None,
    rate_limiter: FreeTierRateLimiter | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    override_llm: BaseLlm | None = None,
) -> BaseLlm:
    """Create or inject a validated free-tier ADK model for a given swarm role."""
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
    )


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
    "extract_user_problem",
    "format_state_block",
    "make_guarded_model",
    "run_differential_stress_test",
]
