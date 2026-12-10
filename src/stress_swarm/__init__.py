"""Algorithmic & Discrete Math Stress-Test Swarm package."""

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
    get_settings,
    validate_free_tier_model,
)
from stress_swarm.sanitize import strip_code_fences
from stress_swarm.schemas import (
    CodeArtifact,
    CounterexampleReport,
    ExecutionResult,
    Language,
    MathAnalysis,
    RepairPatch,
    SwarmTelemetry,
    Verdict,
)

__all__ = [
    "CircuitBreaker",
    "CircuitOpenError",
    "CircuitState",
    "CodeArtifact",
    "CounterexampleReport",
    "ExecutionResult",
    "FreeTierRateLimiter",
    "Language",
    "MathAnalysis",
    "ModelTier",
    "RateLimitExceededError",
    "RepairPatch",
    "SwarmSettings",
    "SwarmTelemetry",
    "Verdict",
    "get_gemini_retry_options",
    "get_model_for_role",
    "get_settings",
    "strip_code_fences",
    "validate_free_tier_model",
]
