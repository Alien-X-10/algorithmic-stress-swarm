"""Resumable evaluation & ablation harness on ``deepmind/code_contests`` (test split)."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from google import genai
from google.genai import types

from stress_swarm.agent import run_swarm
from stress_swarm.config import (
    CircuitBreaker,
    FreeTierRateLimiter,
    ModelTier,
    SwarmSettings,
    get_gemini_retry_options,
    get_settings,
)
from stress_swarm.fuzzer.differential import outputs_match
from stress_swarm.sandbox.runner import DockerSandbox
from stress_swarm.sanitize import strip_code_fences
from stress_swarm.schemas import Verdict

AblationMode = Literal["single_shot", "swarm_no_minimizer", "full_swarm"]


@dataclass(frozen=True)
class ContestTestSuite:
    """Extracted problem statement and official judge tests from ``code_contests``."""

    problem_id: str
    description: str
    difficulty: int
    time_limit_ms: int
    inputs: list[str]
    outputs: list[str]


def _extract_test_pairs(record: dict[str, Any], max_tests: int = 12) -> tuple[list[str], list[str]]:
    inputs: list[str] = []
    outputs: list[str] = []
    for split_key in ("public_tests", "private_tests", "generated_tests"):
        group = record.get(split_key) or {}
        g_in = list(group.get("input") or [])
        g_out = list(group.get("output") or [])
        for inp, out in zip(g_in, g_out, strict=False):
            inputs.append(str(inp))
            outputs.append(str(out))
            if len(inputs) >= max_tests:
                return inputs, outputs
    return inputs, outputs


def parse_code_contests_record(record: dict[str, Any], *, max_tests: int = 12) -> ContestTestSuite:
    """Convert a ``deepmind/code_contests`` row into a ``ContestTestSuite``."""
    tl_raw = record.get("time_limit") or {}
    tl_sec = float(tl_raw.get("seconds") or 2)
    tl_nanos = float(tl_raw.get("nanos") or 0)
    time_limit_ms = max(500, int((tl_sec * 1000.0) + (tl_nanos / 1_000_000.0)))
    inputs, outputs = _extract_test_pairs(record, max_tests=max_tests)
    return ContestTestSuite(
        problem_id=str(record.get("name") or "unknown"),
        description=str(record.get("description") or ""),
        difficulty=int(record.get("difficulty") or 0),
        time_limit_ms=time_limit_ms,
        inputs=inputs,
        outputs=outputs,
    )


def iter_code_contests_problems(
    *,
    split: str = "test",
    limit: int = 10,
    local_jsonl: Path | None = None,
    max_tests_per_problem: int = 12,
) -> Iterator[ContestTestSuite]:
    """Stream problems from local JSONL or HuggingFace ``deepmind/code_contests``."""
    count = 0
    if local_jsonl is not None:
        with local_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                suite = parse_code_contests_record(
                    json.loads(line),
                    max_tests=max_tests_per_problem,
                )
                if suite.description and suite.inputs:
                    yield suite
                    count += 1
                    if count >= limit:
                        return
        return

    from datasets import load_dataset

    ds = load_dataset("deepmind/code_contests", split=split, streaming=True)
    for row in ds:
        suite = parse_code_contests_record(dict(row), max_tests=max_tests_per_problem)
        if suite.description and suite.inputs:
            yield suite
            count += 1
            if count >= limit:
                return


def evaluate_cpp_on_official_tests(
    code: str,
    suite: ContestTestSuite,
    *,
    sandbox: DockerSandbox,
) -> tuple[Verdict, int, int]:
    """Compile C++20 with ``-O2`` inside Docker and score against official judge tests."""
    clean_code = strip_code_fences(code, preferred_language="cpp")
    if not clean_code or not suite.inputs:
        return Verdict.CE if not clean_code else Verdict.ERROR, 0, len(suite.inputs)

    with sandbox.session() as sess:
        bin_path, comp_res = sess.compile_cpp("candidate", clean_code, profile="o2")
        if not comp_res.ok:
            return Verdict.CE, 0, len(suite.inputs)

        passed = 0
        first_fail = Verdict.AC
        for test_in, expected_out in zip(suite.inputs, suite.outputs, strict=True):
            run_res = sess.run_binary(
                bin_path,
                stdin_data=test_in,
                timeout_ms=suite.time_limit_ms,
                profile="o2",
            )
            if not run_res.ok:
                if first_fail == Verdict.AC:
                    first_fail = run_res.verdict
                continue
            if outputs_match(expected_out, run_res.stdout):
                passed += 1
            elif first_fail == Verdict.AC:
                first_fail = Verdict.WA

        final_verdict = Verdict.AC if passed == len(suite.inputs) else first_fail
        return final_verdict, passed, len(suite.inputs)


def _solve_single_shot(
    suite: ContestTestSuite,
    *,
    settings: SwarmSettings,
    limiter: FreeTierRateLimiter,
    breaker: CircuitBreaker,
) -> str:
    """Baseline single-shot solve with ``PRIMARY_MODEL`` (no oracle/fuzzer/repair)."""
    prompt = (
        "Solve the competitive programming problem below in C++20.\n"
        "Include complete headers (e.g. `#include <bits/stdc++.h>`) and output ONLY valid C++20 source code "
        "reading from std::cin and writing to std::cout.\n\n"
        f"{suite.description}"
    )

    def _call() -> str:
        limiter.acquire(ModelTier.PRIMARY, estimated_tokens=max(400, len(prompt) // 4))
        client = genai.Client(
            api_key=settings.gemini_api_key or None,
            http_options=types.HttpOptions(retry_options=get_gemini_retry_options()),
        )
        response = client.models.generate_content(
            model=settings.primary_model,
            contents=prompt,
        )
        return strip_code_fences(response.text or "", preferred_language="cpp")

    return breaker.execute(_call)


def load_completed_keys(output_path: Path) -> set[tuple[str, str]]:
    """Load finished non-ERROR ``(mode, problem_id)`` pairs from a JSONL checkpoint."""
    done: set[tuple[str, str]] = set()
    if not output_path.exists():
        return done
    with output_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                if str(row.get("verdict", "")) != Verdict.ERROR.value:
                    done.add((str(row["mode"]), str(row["problem_id"])))
            except (json.JSONDecodeError, KeyError):
                continue
    return done


async def evaluate_problem(
    suite: ContestTestSuite,
    *,
    mode: AblationMode,
    settings: SwarmSettings,
    sandbox: DockerSandbox,
    limiter: FreeTierRateLimiter,
    breaker: CircuitBreaker,
    num_random_tests: int = 20,
    num_worst_case_tests: int = 2,
    single_shot_solver: Any = None,
    primary_llm: Any = None,
    fast_llm: Any = None,
) -> dict[str, Any]:
    """Run one problem under a specified ablation mode and evaluate against official tests."""
    t0 = time.perf_counter()
    caught_bug_internally = False
    recovered_after_catch = False
    reduction_ratios: list[float] = []
    iterations_used = 1
    error_msg = ""
    candidate_code = ""

    try:
        if mode == "single_shot":
            if single_shot_solver is not None:
                candidate_code = single_shot_solver(suite)
            else:
                candidate_code = _solve_single_shot(
                    suite,
                    settings=settings,
                    limiter=limiter,
                    breaker=breaker,
                )
        else:
            minimize = mode == "full_swarm"
            telemetry = await run_swarm(
                suite.description,
                problem_id=suite.problem_id,
                seed_tests=suite.inputs[:2],
                num_random_tests=num_random_tests,
                num_worst_case_tests=num_worst_case_tests,
                time_limit_ms=suite.time_limit_ms,
                minimize_counterexample=minimize,
                settings=settings,
                sandbox=sandbox,
                primary_llm=primary_llm,
                fast_llm=fast_llm,
            )
            candidate_code = telemetry.final_code
            iterations_used = telemetry.iterations_used
            if telemetry.counterexample_history:
                first_ce = telemetry.counterexample_history[0]
                caught_bug_internally = first_ce.found
                reduction_ratios = [
                    ce.reduction_ratio
                    for ce in telemetry.counterexample_history
                    if ce.found
                ]
                recovered_after_catch = (
                    caught_bug_internally and telemetry.final_verdict == Verdict.AC
                )

        official_verdict, passed, total = evaluate_cpp_on_official_tests(
            candidate_code,
            suite,
            sandbox=sandbox,
        )
    except Exception as exc:
        official_verdict = Verdict.ERROR
        passed = 0
        total = len(suite.inputs)
        error_msg = f"{type(exc).__name__}: {exc}"

    wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    avg_shrink = (
        round(sum(reduction_ratios) / len(reduction_ratios), 4) if reduction_ratios else 0.0
    )
    return {
        "problem_id": suite.problem_id,
        "mode": mode,
        "difficulty": suite.difficulty,
        "solved": official_verdict == Verdict.AC,
        "verdict": official_verdict.value,
        "official_passed": passed,
        "official_total": total,
        "iterations_used": iterations_used,
        "caught_bug_internally": caught_bug_internally,
        "recovered_after_catch": recovered_after_catch,
        "avg_minimizer_reduction": avg_shrink,
        "wall_time_ms": wall_ms,
        "estimated_cost_usd": 0.0,
        "models": {
            "primary": settings.primary_model,
            "fast": settings.fast_model if mode != "single_shot" else None,
        },
        "error": error_msg,
    }


async def run_ablation_suite(
    problems: Iterable[ContestTestSuite],
    *,
    modes: Sequence[AblationMode],
    output_path: Path,
    resume: bool = True,
    settings: SwarmSettings | None = None,
    sandbox: DockerSandbox | None = None,
    num_random_tests: int = 20,
    num_worst_case_tests: int = 2,
    single_shot_solver: Any = None,
    primary_llm: Any = None,
    fast_llm: Any = None,
) -> list[dict[str, Any]]:
    """Run resumable evaluation across problems & modes, streaming results to JSONL."""
    cfg = settings or get_settings()
    sb = sandbox or DockerSandbox(settings=cfg)
    limiter = FreeTierRateLimiter(cfg)
    breaker = CircuitBreaker(
        failure_threshold=cfg.circuit_breaker_failure_threshold,
        reset_timeout_seconds=cfg.circuit_breaker_reset_seconds,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    completed = load_completed_keys(output_path) if resume else set()
    file_mode = "a" if resume and output_path.exists() else "w"

    problem_list = list(problems)
    total_problems = len(problem_list)
    records: list[dict[str, Any]] = []

    with output_path.open(file_mode, encoding="utf-8") as fh:
        for mode in modes:
            print(
                f"[ablation] Starting mode='{mode}' ({total_problems} problem(s))",
                flush=True,
            )
            for idx, suite in enumerate(problem_list, start=1):
                key = (mode, suite.problem_id)
                if key in completed:
                    print(
                        f"[ablation] [{idx}/{total_problems}] Skipping cached mode='{mode}' "
                        f"problem='{suite.problem_id}'",
                        flush=True,
                    )
                    continue
                print(
                    f"[ablation] [{idx}/{total_problems}] Running mode='{mode}' "
                    f"problem='{suite.problem_id}' (tests={len(suite.inputs)}, "
                    f"tl={suite.time_limit_ms}ms)...",
                    flush=True,
                )
                record = await evaluate_problem(
                    suite,
                    mode=mode,
                    settings=cfg,
                    sandbox=sb,
                    limiter=limiter,
                    breaker=breaker,
                    num_random_tests=num_random_tests,
                    num_worst_case_tests=num_worst_case_tests,
                    single_shot_solver=single_shot_solver,
                    primary_llm=primary_llm,
                    fast_llm=fast_llm,
                )
                fh.write(json.dumps(record) + "\n")
                fh.flush()
                records.append(record)
                completed.add(key)
                err_suffix = f" error={record['error']}" if record.get("error") else ""
                print(
                    f"[ablation] [{idx}/{total_problems}] Finished mode='{mode}' "
                    f"problem='{suite.problem_id}' -> verdict={record['verdict']} "
                    f"passed={record['official_passed']}/{record['official_total']} "
                    f"iters={record['iterations_used']} time={record['wall_time_ms']:.1f}ms"
                    f"{err_suffix}",
                    flush=True,
                )
            print(f"[ablation] Completed mode='{mode}'", flush=True)

    return records


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Resumable ablation evaluation on deepmind/code_contests (test split)."
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["single_shot", "swarm_no_minimizer", "full_swarm"],
        default=["single_shot", "swarm_no_minimizer", "full_swarm"],
    )
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--local-jsonl", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("benchmarks/results/ablation.jsonl"),
    )
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--num-random", type=int, default=20)
    parser.add_argument("--num-worst", type=int, default=2)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    settings = get_settings()
    source_desc = str(args.local_jsonl) if args.local_jsonl else f"deepmind/code_contests:{args.split}"
    print(
        f"[ablation] Loading up to {args.limit} problem(s) from {source_desc}...",
        flush=True,
    )
    problems = list(
        iter_code_contests_problems(
            split=args.split,
            limit=args.limit,
            local_jsonl=args.local_jsonl,
        )
    )
    print(
        f"[ablation] Loaded {len(problems)} problem(s): {[p.problem_id for p in problems]}",
        flush=True,
    )
    if not problems:
        print("No evaluation problems loaded.", file=sys.stderr)
        return 1

    records = asyncio.run(
        run_ablation_suite(
            problems,
            modes=args.modes,
            output_path=args.output,
            resume=not args.no_resume,
            settings=settings,
            num_random_tests=args.num_random,
            num_worst_case_tests=args.num_worst,
        )
    )
    print(f"Evaluated {len(records)} new run(s); checkpoint saved to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
