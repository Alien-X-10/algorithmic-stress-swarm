"""Mocked ADK trajectory, live-Docker repair-loop, and CLI tests (M4)."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import docker
import pytest
from google.adk.agents import LlmAgent, LoopAgent, ParallelAgent, SequentialAgent
from google.adk.models.base_llm import BaseLlm
from google.adk.models.google_llm import Gemini
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.genai import types
from pydantic import PrivateAttr

from stress_swarm import cli
from stress_swarm.agent import build_root_agent, root_agent, run_swarm
from stress_swarm.config import SwarmSettings
from stress_swarm.schemas import (
    AntiTestBundle,
    CodeArtifact,
    Language,
    MathAnalysis,
    RepairPatch,
    Verdict,
)


def _docker_available() -> bool:
    try:
        docker.from_env().ping()
        return True
    except Exception:
        return False


class ScriptedSwarmLlm(BaseLlm):
    """Deterministic role-aware mock ``BaseLlm`` for testing full Google ADK trajectories."""

    _calls: list[str] = PrivateAttr(default_factory=list)
    _repair_count: int = PrivateAttr(default=0)
    _payloads: dict[str, Any] = PrivateAttr(default_factory=dict)

    def __init__(self, *, model: str, payloads: dict[str, Any]) -> None:
        super().__init__(model=model)
        self._payloads = payloads

    @classmethod
    def supported_models(cls) -> list[str]:
        return [r".*"]

    async def generate_content_async(
        self,
        llm_request: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        sys_inst = ""
        if llm_request.config and llm_request.config.system_instruction:
            sys_inst = str(llm_request.config.system_instruction)

        if "MathAnalysis" in sys_inst and "Problem Statement:" in sys_inst and "RepairAgent" not in sys_inst and "BruteForceOracleAgent" not in sys_inst and "OptimalSolverAgent" not in sys_inst and "AntiTestGeneratorAgent" not in sys_inst:
            key = "math_reducer"
        elif "BruteForceOracleAgent" in sys_inst:
            key = "oracle"
        elif "OptimalSolverAgent" in sys_inst:
            key = "optimal"
        elif "AntiTestGeneratorAgent" in sys_inst:
            key = "antitest"
        elif "RepairAgent" in sys_inst:
            self._repair_count += 1
            key = f"repair_{self._repair_count}"
            if key not in self._payloads:
                key = "repair"
        else:
            key = "unknown"

        self._calls.append(key)
        payload = self._payloads[key]
        if hasattr(payload, "model_dump_json"):
            text = payload.model_dump_json()
        elif isinstance(payload, dict):
            text = json.dumps(payload)
        else:
            text = str(payload)

        yield LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=text)],
            ),
            turn_complete=True,
        )


def _sample_payloads(*, include_fence_on_repair: bool = True) -> dict[str, Any]:
    math_analysis = MathAnalysis(
        problem_summary="Given N integers, compute the sum of distinct elements.",
        input_constraints=["1 <= N <= 1e5", "1 <= a_i <= 1e9"],
        invariants=["Result depends only on the underlying mathematical set of values."],
        recurrences_or_observations=["Sort and deduplicate, or insert into hash set."],
        target_time_complexity="O(N log N)",
        target_space_complexity="O(N)",
        edge_case_catalog=["All equal", "Non-adjacent duplicates", "Single element"],
        algorithmic_strategy="Sort array, then skip elements equal to predecessor.",
        brute_force_strategy="Insert into std::set and sum.",
    )

    oracle = CodeArtifact(
        language=Language.CPP20,
        code="""#include <iostream>
#include <set>
int main() {
    int n;
    if (!(std::cin >> n)) return 0;
    std::set<long long> s;
    for (int i = 0; i < n; ++i) {
        long long x;
        std::cin >> x;
        s.insert(x);
    }
    long long ans = 0;
    for (long long v : s) ans += v;
    std::cout << ans << "\\n";
    return 0;
}""",
    )

    # Deliberately buggy optimal solver: skips sorting before deduplicating!
    buggy_optimal = CodeArtifact(
        language=Language.CPP20,
        code="""#include <iostream>
#include <vector>
int main() {
    int n;
    if (!(std::cin >> n)) return 0;
    std::vector<long long> a(n);
    for (int i = 0; i < n; ++i) std::cin >> a[i];
    long long ans = 0;
    for (int i = 0; i < n; ++i) {
        if (i == 0 || a[i] != a[i - 1]) ans += a[i];
    }
    std::cout << ans << "\\n";
    return 0;
}""",
    )

    antitest = AntiTestBundle(
        validator_py="""import sys
toks = sys.stdin.read().split()
if not toks:
    sys.exit(1)
n = int(toks[0])
if n < 1 or n > 200000 or len(toks) != n + 1:
    sys.exit(1)
vals = [int(x) for x in toks[1:]]
if any(v < 1 or v > 10**9 for v in vals):
    sys.exit(1)
""",
        random_generator_py="""import random, sys
rng = random.Random(int(sys.argv[1]))
n = rng.randint(4, 9)
vals = [rng.randint(1, 6) for _ in range(n)]
print(n)
print(" ".join(map(str, vals)))
""",
        worst_case_generator_py="""import sys
n = 50000
print(n)
print(" ".join(str((i % 1000) + 1) for i in range(n)))
""",
        edge_cases=["1\n42\n", "4\n5 1 5 2\n"],
    )

    fixed_cpp = """#include <algorithm>
#include <iostream>
#include <vector>
int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    int n;
    if (!(std::cin >> n)) return 0;
    std::vector<long long> a(n);
    for (int i = 0; i < n; ++i) std::cin >> a[i];
    std::sort(a.begin(), a.end());
    a.erase(std::unique(a.begin(), a.end()), a.end());
    long long ans = 0;
    for (long long v : a) ans += v;
    std::cout << ans << "\\n";
    return 0;
}"""
    if include_fence_on_repair:
        fixed_cpp = f"```cpp\n{fixed_cpp}\n```"

    repair = RepairPatch(
        diagnosis="Solver only skipped adjacent duplicates without sorting first.",
        root_cause="Non-adjacent duplicates such as [1, 2, 1] were summed twice.",
        fixed_code=fixed_cpp,
        language=Language.CPP20,
    )

    return {
        "math_reducer": math_analysis,
        "oracle": oracle,
        "optimal": buggy_optimal,
        "antitest": antitest,
        "repair": repair,
    }


def test_root_agent_topology_and_free_tier_models() -> None:
    from stress_swarm.config import get_settings

    active = get_settings()
    assert isinstance(root_agent, SequentialAgent)
    assert root_agent.name == "AlgorithmicStressSwarm"
    assert len(root_agent.sub_agents) == 3

    stage1, stage2, stage3 = root_agent.sub_agents
    assert isinstance(stage1, LlmAgent)
    assert stage1.name == "MathReducerAgent"
    assert stage1.model.model == active.primary_model

    assert isinstance(stage2, ParallelAgent)
    assert stage2.name == "SynthesisSquad"
    assert len(stage2.sub_agents) == 3
    squad_models = {sub.name: sub.model.model for sub in stage2.sub_agents}
    assert squad_models == {
        "BruteForceOracleAgent": active.fast_model,
        "OptimalSolverAgent": active.primary_model,
        "AntiTestGeneratorAgent": active.fast_model,
    }

    assert isinstance(stage3, LoopAgent)
    assert stage3.name == "RepairLoop"
    assert stage3.max_iterations == 3
    assert [sub.name for sub in stage3.sub_agents] == [
        "DifferentialStressVerifier",
        "RepairAgent",
    ]
    repair_agent = stage3.sub_agents[1]
    assert isinstance(repair_agent, LlmAgent)
    assert repair_agent.model.model == active.primary_model

    # Default (no .env override) topology routes strictly to gemini-3.8-flash / gemini-3.5-flash-lite
    default_root = build_root_agent(settings=SwarmSettings(_env_file=None))
    d1, d2, d3 = default_root.sub_agents
    assert d1.model.model == "gemini-3.8-flash"
    assert {sub.name: sub.model.model for sub in d2.sub_agents} == {
        "BruteForceOracleAgent": "gemini-3.5-flash-lite",
        "OptimalSolverAgent": "gemini-3.8-flash",
        "AntiTestGeneratorAgent": "gemini-3.5-flash-lite",
    }
    assert d3.sub_agents[1].model.model == "gemini-3.8-flash"

    # Every LlmAgent must wrap Gemini with HttpRetryOptions & before_model_callback
    all_llm_agents = [stage1, *stage2.sub_agents, repair_agent, d1, *d2.sub_agents, d3.sub_agents[1]]
    for llm_agent in all_llm_agents:
        assert isinstance(llm_agent, LlmAgent)
        assert isinstance(llm_agent.model, Gemini)
        assert llm_agent.before_model_callback is not None
        opts = llm_agent.model.retry_options
        assert opts is not None
        assert opts.initial_delay == 2.0
        assert opts.exp_base == 2.0
        assert opts.max_delay == 30.0
        assert opts.attempts == 6
        assert opts.http_status_codes == [429, 500, 502, 503, 504]

    # Verify C++ synthesis and repair instructions explicitly require complete headers & angle brackets
    from types import SimpleNamespace

    from stress_swarm.agents.repair_loop import _repair_instruction
    from stress_swarm.agents.synthesis_squad import _optimal_instruction, _oracle_instruction

    dummy_ctx = SimpleNamespace(
        user_content=None,
        state={"problem_statement": "Sample", "math_analysis": {}},
    )

    for instr_fn in (_oracle_instruction, _optimal_instruction, _repair_instruction):
        prompt_text = instr_fn(dummy_ctx)  # type: ignore[arg-type]
        assert "#include <bits/stdc++.h>" in prompt_text
        assert "vector<long long>" in prompt_text


@pytest.mark.integration
async def test_mocked_adk_trajectory_with_stub_fuzzer() -> None:
    payloads = _sample_payloads()
    primary_mock = ScriptedSwarmLlm(model="gemini-3.8-flash", payloads=payloads)
    fast_mock = ScriptedSwarmLlm(model="gemini-3.5-flash-lite", payloads=payloads)

    class StubFuzzer:
        def __init__(self) -> None:
            self.runs = 0

        def run(self, *, optimal_code: str, **kwargs: Any) -> Any:
            from stress_swarm.schemas import CounterexampleReport

            self.runs += 1
            if "std::sort" not in optimal_code:
                return CounterexampleReport(
                    found=True,
                    verdict=Verdict.WA,
                    failure_category="wrong_answer",
                    original_input="6\n9 4 1 9 2 8\n",
                    minimized_input="3\n1 2 1\n",
                    oracle_output="3",
                    optimal_output="4",
                    tests_run=3,
                    minimizer_steps=4,
                )
            return CounterexampleReport(
                found=False,
                verdict=Verdict.AC,
                tests_run=15,
                worst_case_elapsed_ms=11.4,
            )

    fuzzer = StubFuzzer()
    telemetry = await run_swarm(
        "Compute the sum of distinct values in an array of N integers.",
        problem_id="distinct-sum-mock",
        fuzzer=fuzzer,  # type: ignore[arg-type]
        primary_llm=primary_mock,
        fast_llm=fast_mock,
    )

    assert telemetry.final_verdict == Verdict.AC
    assert telemetry.status == "completed"
    assert telemetry.estimated_cost_usd == 0.0
    assert telemetry.iterations_used == 2
    assert fuzzer.runs == 2
    assert "math_reducer" in primary_mock._calls
    assert "optimal" in primary_mock._calls
    assert "repair" in primary_mock._calls
    assert set(fast_mock._calls) == {"oracle", "antitest"}
    assert telemetry.counterexample_history[0].verdict == Verdict.WA
    assert telemetry.counterexample_history[1].verdict == Verdict.AC
    assert "std::sort" in telemetry.final_code
    assert "+    std::sort" in telemetry.unified_diff
    assert telemetry.rate_limit_stats["tiers"]["primary"]["total_requests"] == 3
    assert telemetry.rate_limit_stats["tiers"]["fast"]["total_requests"] == 2


@pytest.mark.integration
async def test_synthesis_squad_parallel_jitter_prevents_t0_burst() -> None:
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService

    from stress_swarm.agents.synthesis_squad import build_synthesis_squad
    from stress_swarm.config import FreeTierRateLimiter

    payloads = _sample_payloads()
    call_times: list[tuple[str, float]] = []
    t_start = time.monotonic()

    class TimedMockLlm(ScriptedSwarmLlm):
        async def generate_content_async(
            self,
            llm_request: LlmRequest,
            stream: bool = False,
        ) -> AsyncGenerator[LlmResponse, None]:
            elapsed = time.monotonic() - t_start
            async for resp in super().generate_content_async(llm_request, stream=stream):
                call_times.append((self._calls[-1], elapsed))
                yield resp

    settings = SwarmSettings(
        _env_file=None,
        rate_limit_jitter_min_seconds=0.2,
        rate_limit_jitter_max_seconds=1.0,
    )
    limiter = FreeTierRateLimiter(settings)
    squad = build_synthesis_squad(
        settings=settings,
        rate_limiter=limiter,
        primary_llm=TimedMockLlm(model="gemini-3.8-flash", payloads=payloads),
        fast_llm=TimedMockLlm(model="gemini-3.5-flash-lite", payloads=payloads),
    )

    session_service = InMemorySessionService()
    await session_service.create_session(
        app_name="jitter_test",
        user_id="u1",
        session_id="s1",
        state={
            "problem_statement": "Sum distinct values.",
            "math_analysis": payloads["math_reducer"].model_dump(),
        },
    )
    runner = Runner(app_name="jitter_test", agent=squad, session_service=session_service)
    t_start = time.monotonic()
    try:
        async for _ in runner.run_async(
            user_id="u1",
            session_id="s1",
            new_message=types.Content(
                role="user",
                parts=[types.Part.from_text(text="Sum distinct values.")],
            ),
        ):
            pass
    finally:
        await runner.close()

    assert len(call_times) == 3
    assert all(elapsed >= 0.18 for _, elapsed in call_times)
    snap = limiter.snapshot()
    assert snap["tiers"]["primary"]["total_requests"] == 1
    assert snap["tiers"]["fast"]["total_requests"] == 2


async def test_guarded_gemini_retries_transient_transport_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx
    from google.adk.models.google_llm import Gemini

    from stress_swarm.agents import GuardedGemini
    from stress_swarm.config import CircuitBreaker, FreeTierRateLimiter, ModelTier

    settings = SwarmSettings(_env_file=None)
    limiter = FreeTierRateLimiter(settings)
    breaker = CircuitBreaker(failure_threshold=2, reset_timeout_seconds=10.0)
    model = GuardedGemini(
        model="gemini-3.8-flash",
        tier=ModelTier.PRIMARY,
        rate_limiter=limiter,
        circuit_breaker=breaker,
        transport_retries=2,
        transport_retry_base_delay=0.0,
    )

    attempts = 0

    async def fake_super_gen(
        _self: Gemini,
        _req: LlmRequest,
        stream: bool = False,
    ) -> AsyncGenerator[LlmResponse, None]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.RemoteProtocolError("Server disconnected without sending a response.")
        yield LlmResponse(
            content=types.Content(role="model", parts=[types.Part.from_text(text="ok")]),
            turn_complete=True,
        )

    monkeypatch.setattr(Gemini, "generate_content_async", fake_super_gen)
    req = LlmRequest(
        model="gemini-3.8-flash",
        contents=[types.Content(role="user", parts=[types.Part.from_text(text="hi")])],
    )
    chunks = [resp async for resp in model.generate_content_async(req)]
    assert len(chunks) == 1
    assert attempts == 2
    assert breaker.consecutive_failures == 0
    assert breaker.trip_count == 0


@pytest.mark.sandbox
@pytest.mark.integration
async def test_adk_swarm_end_to_end_live_docker_repair() -> None:
    if not _docker_available():
        pytest.fail("Docker daemon not available for live ADK + Docker end-to-end test.")

    payloads = _sample_payloads(include_fence_on_repair=True)
    primary_mock = ScriptedSwarmLlm(model="gemini-3.8-flash", payloads=payloads)
    fast_mock = ScriptedSwarmLlm(model="gemini-3.5-flash-lite", payloads=payloads)
    settings = SwarmSettings(_env_file=None, sandbox_time_limit_ms=1500)

    telemetry = await run_swarm(
        "Compute the sum of distinct values in an array of N integers.",
        problem_id="distinct-sum-live-docker",
        num_random_tests=10,
        num_worst_case_tests=1,
        settings=settings,
        primary_llm=primary_mock,
        fast_llm=fast_mock,
    )

    assert telemetry.final_verdict == Verdict.AC
    assert telemetry.status == "completed"
    assert telemetry.iterations_used == 2
    assert telemetry.counterexample_history[0].verdict == Verdict.WA
    assert telemetry.counterexample_history[0].minimized_size_bytes <= telemetry.counterexample_history[0].original_size_bytes
    assert telemetry.counterexample_history[1].verdict == Verdict.AC
    assert telemetry.counterexample_history[1].worst_case_elapsed_ms is not None
    assert "std::sort" in telemetry.final_code
    assert telemetry.unified_diff


def test_cli_json_output_smoke(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    from stress_swarm.schemas import CounterexampleReport, SwarmTelemetry

    fake_telemetry = SwarmTelemetry(
        problem_id="smoke-1",
        status="completed",
        final_verdict=Verdict.AC,
        iterations_used=1,
        models_used={"primary": "gemini-3.8-flash", "fast": "gemini-3.5-flash-lite"},
        estimated_cost_usd=0.0,
        wall_time_ms=123.4,
        counterexample_history=[CounterexampleReport(found=False, verdict=Verdict.AC, tests_run=10)],
        final_code="int main() { return 0; }",
    )
    monkeypatch.setattr(cli, "run_swarm_sync", lambda *a, **kw: fake_telemetry)

    rc = cli.main(["--problem", "Sum two numbers", "--problem-id", "smoke-1", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["problem_id"] == "smoke-1"
    assert parsed["final_verdict"] == "AC"
    assert parsed["estimated_cost_usd"] == 0.0
    assert build_root_agent is not None


@pytest.mark.integration
async def test_repair_loop_respects_max_iterations_and_verifies_third_repair() -> None:
    payloads = _sample_payloads()
    # Keep returning buggy code for repair_1, repair_2, and fixed code on repair_3
    buggy_patch = RepairPatch(
        diagnosis="Still missing edge case.",
        root_cause="Placeholder buggy patch.",
        fixed_code=payloads["optimal"].code,
        language=Language.CPP20,
    )
    payloads["repair_1"] = buggy_patch
    payloads["repair_2"] = buggy_patch
    payloads["repair_3"] = payloads["repair"]

    primary_mock = ScriptedSwarmLlm(model="gemini-3.8-flash", payloads=payloads)
    fast_mock = ScriptedSwarmLlm(model="gemini-3.5-flash-lite", payloads=payloads)

    class StubFuzzer:
        def __init__(self) -> None:
            self.runs = 0

        def run(self, *, optimal_code: str, **kwargs: Any) -> Any:
            from stress_swarm.schemas import CounterexampleReport

            self.runs += 1
            if "std::sort" not in optimal_code:
                return CounterexampleReport(
                    found=True,
                    verdict=Verdict.WA,
                    failure_category="wrong_answer",
                    original_input="3\n1 2 1\n",
                    minimized_input="3\n1 2 1\n",
                    oracle_output="3",
                    optimal_output="4",
                    tests_run=1,
                )
            return CounterexampleReport(found=False, verdict=Verdict.AC, tests_run=10)

    fuzzer = StubFuzzer()
    telemetry = await run_swarm(
        "Compute sum of distinct values.",
        problem_id="max-iter-3",
        fuzzer=fuzzer,  # type: ignore[arg-type]
        primary_llm=primary_mock,
        fast_llm=fast_mock,
    )

    assert telemetry.final_verdict == Verdict.AC
    assert fuzzer.runs == 4  # 3 in-loop checks + 1 final verification after 3rd repair
    assert telemetry.iterations_used == 4
    assert [c for c in primary_mock._calls if c.startswith("repair")] == [
        "repair_1",
        "repair_2",
        "repair_3",
    ]


@pytest.mark.sandbox
@pytest.mark.integration
async def test_ablation_harness_resume_and_report_generator(tmp_path: Path) -> None:
    if not _docker_available():
        pytest.fail("Docker daemon not available for benchmark evaluation test.")

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from benchmarks.report_generator import aggregate_records, render_markdown_report
    from benchmarks.run_ablation import (
        iter_code_contests_problems,
        load_completed_keys,
        run_ablation_suite,
    )

    sample_jsonl = tmp_path / "code_contests_sample.jsonl"
    record = {
        "name": "distinct-sum-bench",
        "description": "Compute the sum of distinct values in an array of N integers.",
        "difficulty": 2,
        "time_limit": {"seconds": 2, "nanos": 0},
        "public_tests": {"input": ["3\n1 2 1\n", "4\n5 5 5 5\n"], "output": ["3\n", "5\n"]},
        "private_tests": {"input": ["5\n10 20 10 30 20\n"], "output": ["60\n"]},
    }
    sample_jsonl.write_text(json.dumps(record) + "\n", encoding="utf-8")

    problems = list(iter_code_contests_problems(local_jsonl=sample_jsonl, limit=5))
    assert len(problems) == 1
    assert len(problems[0].inputs) == 3

    payloads = _sample_payloads()
    settings = SwarmSettings(_env_file=None, sandbox_time_limit_ms=1500)
    out_jsonl = tmp_path / "ablation.jsonl"

    # Single-shot uses buggy code (fails WA); full_swarm catches and repairs to AC!
    def _single_shot_buggy(_suite: Any) -> str:
        return payloads["optimal"].code

    first_records = await run_ablation_suite(
        problems,
        modes=["single_shot", "full_swarm"],
        output_path=out_jsonl,
        resume=True,
        settings=settings,
        num_random_tests=8,
        num_worst_case_tests=1,
        single_shot_solver=_single_shot_buggy,
        primary_llm=ScriptedSwarmLlm(model="gemini-3.8-flash", payloads=payloads),
        fast_llm=ScriptedSwarmLlm(model="gemini-3.5-flash-lite", payloads=payloads),
    )
    assert len(first_records) == 2

    by_mode = {r["mode"]: r for r in first_records}
    assert by_mode["single_shot"]["solved"] is False
    assert by_mode["single_shot"]["verdict"] == "WA"
    assert by_mode["full_swarm"]["solved"] is True
    assert by_mode["full_swarm"]["verdict"] == "AC"
    assert by_mode["full_swarm"]["caught_bug_internally"] is True
    assert by_mode["full_swarm"]["recovered_after_catch"] is True
    assert by_mode["full_swarm"]["estimated_cost_usd"] == 0.0

    # Verify resumability skips already-completed (mode, problem_id) entries
    assert len(load_completed_keys(out_jsonl)) == 2
    resumed_records = await run_ablation_suite(
        problems,
        modes=["single_shot", "full_swarm"],
        output_path=out_jsonl,
        resume=True,
        settings=settings,
        single_shot_solver=_single_shot_buggy,
        primary_llm=ScriptedSwarmLlm(model="gemini-3.8-flash", payloads=payloads),
        fast_llm=ScriptedSwarmLlm(model="gemini-3.5-flash-lite", payloads=payloads),
    )
    assert resumed_records == []

    # Verify report generator aggregates and renders Markdown ablation table
    aggregates = aggregate_records(first_records)
    assert [a.mode for a in aggregates] == ["single_shot", "full_swarm"]
    assert aggregates[0].pass_at_1_pct == pytest.approx(0.0)
    assert aggregates[1].pass_at_1_pct == pytest.approx(100.0)
    assert aggregates[1].repair_recovery_pct == pytest.approx(100.0)

    md = render_markdown_report(first_records)
    assert "| `single_shot` |" in md
    assert "| `full_swarm` |" in md
    assert "$0.00" in md


