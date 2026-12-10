"""MathReducerAgent: formal discrete-math reduction, invariants, bounds, and edge-case catalog."""

from __future__ import annotations

from google.adk.agents import LlmAgent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.base_llm import BaseLlm

from stress_swarm.agents import extract_user_problem, make_guarded_model
from stress_swarm.config import CircuitBreaker, FreeTierRateLimiter, SwarmSettings
from stress_swarm.schemas import MathAnalysis


def _math_reducer_instruction(ctx: ReadonlyContext) -> str:
    problem = extract_user_problem(ctx.user_content, ctx.state)
    return (
        "You are a Staff Competitive Programmer and Discrete Mathematician.\n"
        "Analyze the algorithmic problem below and produce a rigorous MathAnalysis JSON object.\n"
        "Requirements:\n"
        "1. Identify exact input constraints and data types (watch for 64-bit integer overflow).\n"
        "2. Derive mathematical invariants, exchange arguments, DP recurrences, or graph lemmas.\n"
        "3. Specify target_time_complexity and target_space_complexity.\n"
        "4. Enumerate an exhaustive edge_case_catalog (N=0/1, equal values, negative values, max N, disconnected/cyclic cases).\n"
        "5. Provide both an optimal algorithmic_strategy and a dead-simple brute_force_strategy for small inputs.\n\n"
        f"Problem Statement:\n{problem}\n"
    )


def build_math_reducer_agent(
    *,
    settings: SwarmSettings | None = None,
    rate_limiter: FreeTierRateLimiter | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    override_llm: BaseLlm | None = None,
) -> LlmAgent:
    """Build the Stage-1 ``MathReducerAgent`` using ``PRIMARY_MODEL``."""
    model = make_guarded_model(
        "math_reducer",
        settings=settings,
        rate_limiter=rate_limiter,
        circuit_breaker=circuit_breaker,
        override_llm=override_llm,
    )
    return LlmAgent(
        name="MathReducerAgent",
        description="Extracts discrete math invariants, recurrences, asymptotic bounds, and edge cases.",
        model=model,
        instruction=_math_reducer_instruction,
        output_schema=MathAnalysis,
        output_key="math_analysis",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
    )
