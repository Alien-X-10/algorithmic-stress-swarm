"""Root Google ADK SequentialAgent exposing ``root_agent`` and swarm runner APIs."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import Sequence
from typing import Any

from google.adk.agents import SequentialAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from stress_swarm.agents.math_reducer import build_math_reducer_agent
from stress_swarm.agents.repair_loop import build_repair_loop
from stress_swarm.agents.synthesis_squad import build_synthesis_squad
from stress_swarm.config import (
    CircuitBreaker,
    FreeTierRateLimiter,
    SwarmSettings,
    get_settings,
)
from stress_swarm.fuzzer.differential import DifferentialFuzzer
from stress_swarm.sandbox.runner import DockerSandbox
from stress_swarm.schemas import CounterexampleReport, SwarmTelemetry, Verdict


def build_root_agent(
    *,
    settings: SwarmSettings | None = None,
    sandbox: DockerSandbox | None = None,
    fuzzer: DifferentialFuzzer | None = None,
    rate_limiter: FreeTierRateLimiter | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    primary_llm: BaseLlm | None = None,
    fast_llm: BaseLlm | None = None,
) -> SequentialAgent:
    """Build the 3-stage Google ADK ``SequentialAgent`` root swarm."""
    cfg = settings or get_settings()
    limiter = rate_limiter or FreeTierRateLimiter(cfg)
    breaker = circuit_breaker or CircuitBreaker(
        failure_threshold=cfg.circuit_breaker_failure_threshold,
        reset_timeout_seconds=cfg.circuit_breaker_reset_seconds,
    )
    sb = sandbox or DockerSandbox(settings=cfg)
    active_fuzzer = fuzzer or DifferentialFuzzer(sandbox=sb, settings=cfg)

    math_reducer = build_math_reducer_agent(
        settings=cfg,
        rate_limiter=limiter,
        circuit_breaker=breaker,
        override_llm=primary_llm,
    )
    synthesis_squad = build_synthesis_squad(
        settings=cfg,
        rate_limiter=limiter,
        circuit_breaker=breaker,
        primary_llm=primary_llm,
        fast_llm=fast_llm,
    )
    repair_loop = build_repair_loop(
        settings=cfg,
        sandbox=sb,
        fuzzer=active_fuzzer,
        rate_limiter=limiter,
        circuit_breaker=breaker,
        override_llm=primary_llm,
    )

    return SequentialAgent(
        name="AlgorithmicStressSwarm",
        description=(
            "Three-stage Google ADK swarm: discrete math reduction -> parallel synthesis "
            "(brute-force oracle, optimal solver, anti-tests) -> differential & repair loop."
        ),
        sub_agents=[math_reducer, synthesis_squad, repair_loop],
    )


async def run_swarm(
    problem_statement: str,
    *,
    problem_id: str = "ad-hoc",
    seed_tests: Sequence[str] = (),
    num_random_tests: int = 25,
    num_worst_case_tests: int = 2,
    time_limit_ms: int | None = None,
    minimize_counterexample: bool = True,
    settings: SwarmSettings | None = None,
    sandbox: DockerSandbox | None = None,
    fuzzer: DifferentialFuzzer | None = None,
    primary_llm: BaseLlm | None = None,
    fast_llm: BaseLlm | None = None,
) -> SwarmTelemetry:
    """Execute the full ADK stress-test swarm on a problem and return typed telemetry."""
    cfg = settings or get_settings()
    limiter = FreeTierRateLimiter(cfg)
    breaker = CircuitBreaker(
        failure_threshold=cfg.circuit_breaker_failure_threshold,
        reset_timeout_seconds=cfg.circuit_breaker_reset_seconds,
    )
    agent = build_root_agent(
        settings=cfg,
        sandbox=sandbox,
        fuzzer=fuzzer,
        rate_limiter=limiter,
        circuit_breaker=breaker,
        primary_llm=primary_llm,
        fast_llm=fast_llm,
    )

    session_service = InMemorySessionService()
    app_name = "algorithmic_stress_swarm"
    user_id = "swarm_runner"
    session_id = f"{problem_id}_{uuid.uuid4().hex[:8]}"

    initial_state: dict[str, Any] = {
        "problem_statement": problem_statement,
        "seed_tests": list(seed_tests),
        "num_random_tests": num_random_tests,
        "num_worst_case_tests": num_worst_case_tests,
        "time_limit_ms": time_limit_ms or cfg.sandbox_time_limit_ms,
        "minimize_counterexample": minimize_counterexample,
        "counterexample_history": [],
        "repair_iterations": 0,
        "needs_final_verification": False,
        "unified_diff": "",
    }
    await session_service.create_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
        state=initial_state,
    )

    runner = Runner(app_name=app_name, agent=agent, session_service=session_service)
    user_message = types.Content(
        role="user",
        parts=[types.Part.from_text(text=problem_statement)],
    )

    t0 = time.perf_counter()
    status = "completed"
    try:
        async for _event in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=user_message,
        ):
            pass
    except Exception:
        status = "error"
        raise
    finally:
        await runner.close()

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    final_session = await session_service.get_session(
        app_name=app_name,
        user_id=user_id,
        session_id=session_id,
    )
    final_state = final_session.state if final_session is not None else {}

    history_raw = list(final_state.get("counterexample_history", []) or [])
    history = [CounterexampleReport.model_validate(item) for item in history_raw]
    raw_verdict = final_state.get("final_verdict", Verdict.ERROR.value)
    final_verdict = Verdict(raw_verdict)
    if final_verdict != Verdict.AC and status == "completed":
        status = "counterexample_remaining"

    return SwarmTelemetry(
        problem_id=problem_id,
        status=status,
        final_verdict=final_verdict,
        iterations_used=len(history),
        models_used={
            "primary": cfg.primary_model,
            "fast": cfg.fast_model,
        },
        estimated_cost_usd=0.0,
        wall_time_ms=wall_ms,
        rate_limit_stats=limiter.snapshot(),
        circuit_breaker_stats=breaker.snapshot(),
        counterexample_history=history,
        final_code=str(final_state.get("current_optimal_code", "")),
        unified_diff=str(final_state.get("unified_diff", "")),
    )


def run_swarm_sync(problem_statement: str, **kwargs: Any) -> SwarmTelemetry:
    """Synchronous convenience wrapper around ``run_swarm``."""
    return asyncio.run(run_swarm(problem_statement, **kwargs))


# Exposed at module scope for `adk web` discovery.
root_agent = build_root_agent()
