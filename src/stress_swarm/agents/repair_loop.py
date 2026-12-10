"""RepairLoop: LoopAgent(max_iterations=3) combining DifferentialStressTool and RepairAgent."""

from __future__ import annotations

import difflib
from collections.abc import AsyncGenerator
from typing import Any

from google.adk.agents import BaseAgent, LlmAgent, LoopAgent
from google.adk.agents.callback_context import CallbackContext
from google.adk.agents.invocation_context import InvocationContext
from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.events import Event, EventActions
from google.adk.models.base_llm import BaseLlm
from google.adk.tools import FunctionTool, ToolContext
from pydantic import ConfigDict, PrivateAttr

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
    get_settings,
)
from stress_swarm.fuzzer.differential import DifferentialFuzzer
from stress_swarm.sandbox.runner import DockerSandbox
from stress_swarm.sanitize import strip_code_fences
from stress_swarm.schemas import CounterexampleReport, Language, RepairPatch, Verdict


def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _execute_stress_on_state(
    state: dict[str, Any],
    *,
    fuzzer: DifferentialFuzzer,
) -> dict[str, Any]:
    """Run differential & worst-case fuzzing using current session state artifacts."""
    oracle_art = state.get("oracle_artifact")
    optimal_art = state.get("optimal_artifact")
    anti_bundle = state.get("anti_test_bundle")

    oracle_code = strip_code_fences(str(_get_field(oracle_art, "code", "")), "cpp")
    raw_optimal = state.get("current_optimal_code") or _get_field(optimal_art, "code", "")
    optimal_code = strip_code_fences(str(raw_optimal), "cpp")

    if not state.get("initial_optimal_code") and optimal_code:
        state["initial_optimal_code"] = optimal_code

    validator_py = strip_code_fences(str(_get_field(anti_bundle, "validator_py", "")), "python") or None
    rand_gen_py = (
        strip_code_fences(str(_get_field(anti_bundle, "random_generator_py", "")), "python") or None
    )
    worst_gen_py = (
        strip_code_fences(str(_get_field(anti_bundle, "worst_case_generator_py", "")), "python")
        or None
    )

    edge_cases = list(_get_field(anti_bundle, "edge_cases", []) or [])
    extra_tests = list(state.get("seed_tests", []) or [])
    combined_seeds = [*extra_tests, *edge_cases]

    if not optimal_code:
        report = CounterexampleReport(
            found=True,
            verdict=Verdict.CE,
            failure_category="missing_optimal_code",
            optimal_stderr="OptimalSolverAgent produced empty code.",
        )
    elif not oracle_code:
        report = CounterexampleReport(
            found=True,
            verdict=Verdict.ERROR,
            failure_category="missing_oracle_code",
            optimal_stderr="BruteForceOracleAgent produced empty code.",
        )
    else:
        oracle_lang = Language(_get_field(oracle_art, "language", Language.CPP20))
        optimal_lang = Language(_get_field(optimal_art, "language", Language.CPP20))
        num_random = int(state.get("num_random_tests", 25))
        num_worst = int(state.get("num_worst_case_tests", 2))
        time_limit_ms = state.get("time_limit_ms")
        minimize = bool(state.get("minimize_counterexample", True))

        report = fuzzer.run(
            oracle_code=oracle_code,
            optimal_code=optimal_code,
            validator_code=validator_py,
            random_generator_code=rand_gen_py,
            worst_case_generator_code=worst_gen_py,
            seed_tests=combined_seeds,
            oracle_language=oracle_lang,
            optimal_language=optimal_lang,
            num_random_tests=num_random,
            num_worst_case_tests=num_worst,
            time_limit_ms=int(time_limit_ms) if time_limit_ms is not None else None,
            minimize_counterexample=minimize,
        )

    report_dict = report.model_dump()
    history = list(state.get("counterexample_history", []) or [])
    history.append(report_dict)
    state["counterexample_history"] = history
    state["counterexample_report"] = report_dict
    state["current_optimal_code"] = optimal_code
    state["final_verdict"] = report.verdict.value
    state["needs_final_verification"] = False
    return report_dict


def run_differential_stress_test(tool_context: ToolContext) -> dict[str, Any]:
    """ADK FunctionTool executing differential stress testing and escalating on AC."""
    settings = get_settings()
    fuzzer = DifferentialFuzzer(sandbox=DockerSandbox(settings=settings), settings=settings)
    report_dict = _execute_stress_on_state(tool_context.state, fuzzer=fuzzer)
    if not report_dict.get("found", True):
        tool_context.actions.escalate = True
    return report_dict


DifferentialStressTool = FunctionTool(func=run_differential_stress_test)


class StressVerifierAgent(BaseAgent):
    """Deterministic verifier invoking ``DifferentialFuzzer`` inside Docker each loop iteration."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    _fuzzer: DifferentialFuzzer = PrivateAttr()

    def __init__(
        self,
        *,
        fuzzer: DifferentialFuzzer,
        name: str = "DifferentialStressVerifier",
    ) -> None:
        super().__init__(
            name=name,
            description="Executes differential fuzzing & worst-case TLE checks inside Docker and escalates on AC.",
        )
        self._fuzzer = fuzzer

    async def _run_async_impl(
        self,
        ctx: InvocationContext,
    ) -> AsyncGenerator[Event, None]:
        state_copy = dict(ctx.session.state)
        report_dict = _execute_stress_on_state(state_copy, fuzzer=self._fuzzer)
        iterations = int(state_copy.get("repair_iterations", 0))

        delta: dict[str, Any] = {
            "counterexample_history": state_copy["counterexample_history"],
            "counterexample_report": report_dict,
            "current_optimal_code": state_copy.get("current_optimal_code", ""),
            "initial_optimal_code": state_copy.get("initial_optimal_code", ""),
            "final_verdict": report_dict["verdict"],
            "needs_final_verification": False,
            "repair_iterations": iterations,
        }

        passed = not report_dict.get("found", True)
        actions = EventActions(state_delta=delta, escalate=passed)
        yield Event(
            invocation_id=ctx.invocation_id,
            author=self.name,
            actions=actions,
        )


def _repair_instruction(ctx: ReadonlyContext) -> str:
    problem = extract_user_problem(ctx.user_content, ctx.state)
    analysis = format_state_block(ctx.state.get("math_analysis"))
    report = format_state_block(ctx.state.get("counterexample_report"))
    current_code = ctx.state.get("current_optimal_code") or _get_field(
        ctx.state.get("optimal_artifact"), "code", ""
    )
    return (
        "You are RepairAgent.\n"
        "The current optimal C++20 solution failed automated differential / sanitizer / TLE verification.\n"
        "Analyze the minimized counterexample, compare oracle_output vs optimal_output (or sanitizer/CE stderr), "
        "identify the exact root cause, and return a RepairPatch JSON containing the COMPLETE corrected C++20 source file.\n"
        "Strict formatting rules:\n"
        "- Include complete headers at the top (e.g. `#include <bits/stdc++.h>`); never emit diffs or partial snippets.\n"
        "- Preserve exact C++ angle-bracket syntax (`#include <bits/stdc++.h>`, `std::vector<long long>`, `<<`, `>>`) "
        "without markdown fences.\n\n"
        f"Problem Statement:\n{problem}\n\n"
        f"MathAnalysis:\n{analysis}\n\n"
        f"Current Optimal Code:\n{current_code}\n\n"
        f"Minimized CounterexampleReport:\n{report}\n"
    )


def _after_repair_callback(callback_context: CallbackContext) -> None:
    patch = callback_context.state.get("repair_patch")
    fixed_raw = _get_field(patch, "fixed_code", "")
    if fixed_raw:
        clean_fixed = strip_code_fences(str(fixed_raw), "cpp")
        prev_code = str(callback_context.state.get("current_optimal_code", ""))
        callback_context.state["current_optimal_code"] = clean_fixed
        opt_art = dict(callback_context.state.get("optimal_artifact") or {})
        opt_art["code"] = clean_fixed
        callback_context.state["optimal_artifact"] = opt_art
        callback_context.state["repair_iterations"] = (
            int(callback_context.state.get("repair_iterations", 0)) + 1
        )
        callback_context.state["needs_final_verification"] = True
        initial_code = str(callback_context.state.get("initial_optimal_code", prev_code))
        diff = "".join(
            difflib.unified_diff(
                initial_code.splitlines(keepends=True),
                clean_fixed.splitlines(keepends=True),
                fromfile="optimal_initial.cpp",
                tofile="optimal_repaired.cpp",
            )
        )
        callback_context.state["unified_diff"] = diff
    return None


def build_repair_agent(
    *,
    settings: SwarmSettings | None = None,
    rate_limiter: FreeTierRateLimiter | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    override_llm: BaseLlm | None = None,
) -> LlmAgent:
    """Build ``RepairAgent`` using ``Gemini`` with HTTP retries and jittered pacing."""
    model = make_guarded_model(
        "repair_agent",
        settings=settings,
        rate_limiter=rate_limiter,
        circuit_breaker=circuit_breaker,
        retry_options=get_gemini_retry_options(),
        override_llm=override_llm,
    )
    before_cb = make_rate_limit_before_model_callback(
        "repair_agent",
        settings=settings,
        rate_limiter=rate_limiter,
        circuit_breaker=circuit_breaker,
    )
    return LlmAgent(
        name="RepairAgent",
        description="Repairs failing optimal C++20 code from minimized counterexamples and ASan/UBSan diagnostics.",
        model=model,
        instruction=_repair_instruction,
        before_model_callback=before_cb,
        output_schema=RepairPatch,
        output_key="repair_patch",
        after_agent_callback=_after_repair_callback,
        disallow_transfer_to_parent=True,
        disallow_transfer_to_peers=True,
        include_contents="none",
    )


def build_repair_loop(
    *,
    settings: SwarmSettings | None = None,
    sandbox: DockerSandbox | None = None,
    fuzzer: DifferentialFuzzer | None = None,
    rate_limiter: FreeTierRateLimiter | None = None,
    circuit_breaker: CircuitBreaker | None = None,
    override_llm: BaseLlm | None = None,
) -> LoopAgent:
    """Build Stage-3 ``RepairLoop`` LoopAgent (max_iterations=3) with final verification."""
    cfg = settings or get_settings()
    sb = sandbox or DockerSandbox(settings=cfg)
    active_fuzzer = fuzzer or DifferentialFuzzer(sandbox=sb, settings=cfg)

    verifier = StressVerifierAgent(fuzzer=active_fuzzer)
    repair_agent = build_repair_agent(
        settings=cfg,
        rate_limiter=rate_limiter,
        circuit_breaker=circuit_breaker,
        override_llm=override_llm,
    )

    def _verify_final_repair_if_needed(callback_context: CallbackContext) -> None:
        if callback_context.state.get("needs_final_verification"):
            state_obj = callback_context.state
            state_copy = state_obj.to_dict() if hasattr(state_obj, "to_dict") else dict(state_obj)
            report_dict = _execute_stress_on_state(state_copy, fuzzer=active_fuzzer)
            callback_context.state["counterexample_history"] = state_copy["counterexample_history"]
            callback_context.state["counterexample_report"] = report_dict
            callback_context.state["final_verdict"] = report_dict["verdict"]
            callback_context.state["needs_final_verification"] = False
        return None

    return LoopAgent(
        name="RepairLoop",
        description="Iteratively verifies optimal code in Docker and repairs counterexamples (max 3 iterations).",
        max_iterations=cfg.max_repair_iterations,
        sub_agents=[verifier, repair_agent],
        after_agent_callback=_verify_final_repair_if_needed,
    )
