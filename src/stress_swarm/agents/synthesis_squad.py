"""SynthesisSquad: ParallelAgent synthesizing brute-force oracle, optimal solver, and anti-tests."""

from __future__ import annotations

from google.adk.agents import LlmAgent, ParallelAgent
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.models.base_llm import BaseLlm

from stress_swarm.agents import (
    extract_user_problem,
    format_state_block,
    make_guarded_model,
    make_rate_limit_before_model_callback,
)
from stress_swarm.config import (
    CircuitBreaker,
    FreeTierRateLimiter,
    SwarmSettings,
    get_gemini_retry_options,
)
from stress_swarm.schemas import AntiTestBundle, CodeArtifact


def _oracle_instruction(ctx: ReadonlyContext) -> str:
    problem = extract_user_problem(ctx.user_content, ctx.state)
    analysis = format_state_block(ctx.state.get("math_analysis"))
    return (
        "You are BruteForceOracleAgent.\n"
        "Write a 100% obviously-correct, self-contained C++20 reference oracle (CodeArtifact JSON with language='cpp20') "
        "for SMALL inputs (e.g. N <= 12). Prioritize mathematical simplicity and brute-force exhaustiveness "
        "over speed.\n"
        "Strict formatting rules:\n"
        "- Begin with complete headers including `#include <bits/stdc++.h>` (never omit `#include <...>` headers).\n"
        "- Preserve exact C++ angle-bracket syntax (`#include <bits/stdc++.h>`, `std::vector<long long>`, `std::pair<...>`, `<<`, `>>`).\n"
        "- Read from `std::cin`, write to `std::cout`, use 64-bit `long long` where sums/products can grow, "
        "and emit the complete compilable C++20 source file without markdown fences.\n\n"
        f"Problem Statement:\n{problem}\n\n"
        f"MathAnalysis:\n{analysis}\n"
    )


def _optimal_instruction(ctx: ReadonlyContext) -> str:
    problem = extract_user_problem(ctx.user_content, ctx.state)
    analysis = format_state_block(ctx.state.get("math_analysis"))
    return (
        "You are OptimalSolverAgent.\n"
        "Write an optimal, self-contained, production-quality C++20 solution (CodeArtifact JSON with language='cpp20') "
        "meeting the target time and space complexity in MathAnalysis.\n"
        "Strict formatting rules:\n"
        "- Begin with complete headers including `#include <bits/stdc++.h>` (never omit `#include <...>` headers).\n"
        "- Preserve exact C++ angle-bracket syntax (`#include <bits/stdc++.h>`, `std::vector<long long>`, `std::pair<...>`, `<<`, `>>`).\n"
        "- Use `std::ios::sync_with_stdio(false); std::cin.tie(nullptr);`, guard against signed 32-bit/64-bit overflow, "
        "out-of-bounds indexing, and all cataloged edge cases.\n"
        "- Emit the complete compilable C++20 source file without markdown fences.\n\n"
        f"Problem Statement:\n{problem}\n\n"
        f"MathAnalysis:\n{analysis}\n"
    )


def _antitest_instruction(ctx: ReadonlyContext) -> str:
    problem = extract_user_problem(ctx.user_content, ctx.state)
    analysis = format_state_block(ctx.state.get("math_analysis"))
    return (
        "You are AntiTestGeneratorAgent.\n"
        "Produce an AntiTestBundle JSON containing standalone Python 3.12 scripts and static edge-case inputs:\n"
        "1. validator_py: reads stdin, validates all problem constraints, and exits with code 0 iff valid (non-zero otherwise).\n"
        "2. random_generator_py: reads integer seed from sys.argv[1], uses random.Random(seed), and prints a VALID "
        "small/medium test case (N <= 10) suitable for the brute-force oracle.\n"
        "3. worst_case_generator_py: reads seed from sys.argv[1] and prints a valid max-constraint stress test "
        "targeting TLE and overflow.\n"
        "4. edge_cases: list of raw stdin test strings covering corner cases from edge_case_catalog.\n\n"
        f"Problem Statement:\n{problem}\n\n"
        f"MathAnalysis:\n{analysis}\n"
    )


def build_synthesis_squad(
    *,
    settings: SwarmSettings | None = None,
    rate_limiter: FreeTierRateLimiter | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    primary_llm: BaseLlm | None = None,
    fast_llm: BaseLlm | None = None,
) -> ParallelAgent:
    """Build Stage-2 ``SynthesisSquad`` ParallelAgent with HTTP retries and jittered pacing."""
    retry_options = get_gemini_retry_options()

    oracle_agent = LlmAgent(
        name="BruteForceOracleAgent",
        description="Generates an obviously-correct C++20 brute-force oracle for small inputs.",
        model=make_guarded_model(
            "brute_force_oracle",
            settings=settings,
            rate_limiter=rate_limiter,
            circuit_breaker=circuit_breaker,
            retry_options=retry_options,
            override_llm=fast_llm,
        ),
        instruction=_oracle_instruction,
        before_model_callback=make_rate_limit_before_model_callback(
            "brute_force_oracle",
            settings=settings,
            rate_limiter=rate_limiter,
            circuit_breaker=circuit_breaker,
        ),
        output_schema=CodeArtifact,
        output_key="oracle_artifact",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        include_contents="none",
    )

    optimal_agent = LlmAgent(
        name="OptimalSolverAgent",
        description="Generates the asymptotically optimal C++20 solution.",
        model=make_guarded_model(
            "optimal_solver",
            settings=settings,
            rate_limiter=rate_limiter,
            circuit_breaker=circuit_breaker,
            retry_options=retry_options,
            override_llm=primary_llm,
        ),
        instruction=_optimal_instruction,
        before_model_callback=make_rate_limit_before_model_callback(
            "optimal_solver",
            settings=settings,
            rate_limiter=rate_limiter,
            circuit_breaker=circuit_breaker,
        ),
        output_schema=CodeArtifact,
        output_key="optimal_artifact",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        include_contents="none",
    )

    antitest_agent = LlmAgent(
        name="AntiTestGeneratorAgent",
        description="Generates validator, randomized small generator, worst-case generator, and static edge cases.",
        model=make_guarded_model(
            "anti_test_generator",
            settings=settings,
            rate_limiter=rate_limiter,
            circuit_breaker=circuit_breaker,
            retry_options=retry_options,
            override_llm=fast_llm,
        ),
        instruction=_antitest_instruction,
        before_model_callback=make_rate_limit_before_model_callback(
            "anti_test_generator",
            settings=settings,
            rate_limiter=rate_limiter,
            circuit_breaker=circuit_breaker,
        ),
        output_schema=AntiTestBundle,
        output_key="anti_test_bundle",
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        include_contents="none",
    )

    return ParallelAgent(
        name="SynthesisSquad",
        description="Concurrently synthesizes brute-force oracle, optimal solver, and adversarial test suite.",
        sub_agents=[oracle_agent, optimal_agent, antitest_agent],
    )
