"""CLI entrypoint to solve and stress-test a single problem and print telemetry."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from stress_swarm.agent import run_swarm_sync
from stress_swarm.config import get_settings


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="stress-swarm",
        description="Algorithmic & Discrete Math Stress-Test Swarm ($0 Google ADK + Docker Sandbox).",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "-p",
        "--problem",
        type=str,
        help="Inline problem statement text.",
    )
    source.add_argument(
        "-f",
        "--problem-file",
        type=Path,
        help="Path to a text/markdown file containing the problem statement.",
    )
    parser.add_argument("--problem-id", type=str, default="cli-problem")
    parser.add_argument("--num-random", type=int, default=25)
    parser.add_argument("--num-worst", type=int, default=2)
    parser.add_argument("--time-limit-ms", type=int, default=None)
    parser.add_argument("--no-minimize", action="store_true")
    parser.add_argument(
        "--save-code",
        type=Path,
        default=None,
        help="Optional output path to write the verified C++20 solution.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit full SwarmTelemetry JSON instead of human-readable summary.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.problem_file is not None:
        if not args.problem_file.exists():
            print(f"Error: problem file not found: {args.problem_file}", file=sys.stderr)
            return 2
        problem_text = args.problem_file.read_text(encoding="utf-8")
    else:
        problem_text = str(args.problem)

    settings = get_settings()
    telemetry = run_swarm_sync(
        problem_text,
        problem_id=args.problem_id,
        num_random_tests=args.num_random,
        num_worst_case_tests=args.num_worst,
        time_limit_ms=args.time_limit_ms,
        minimize_counterexample=not args.no_minimize,
        settings=settings,
    )

    if args.save_code is not None and telemetry.final_code:
        args.save_code.write_text(telemetry.final_code, encoding="utf-8")

    if args.json:
        print(telemetry.model_dump_json(indent=2))
    else:
        print(f"Problem ID     : {telemetry.problem_id}")
        print(f"Status         : {telemetry.status}")
        print(f"Final Verdict  : {telemetry.final_verdict.value}")
        print(f"Iterations     : {telemetry.iterations_used}")
        print(
            f"Models ($0.00) : primary={telemetry.models_used.get('primary')} | "
            f"fast={telemetry.models_used.get('fast')}"
        )
        print(f"Wall Time (ms) : {telemetry.wall_time_ms}")
        print(f"Cost (USD)     : ${telemetry.estimated_cost_usd:.2f}")

        for idx, report in enumerate(telemetry.counterexample_history, start=1):
            print(f"\n--- Iteration {idx}: {report.verdict.value} ({report.failure_category or 'passed'}) ---")
            if report.found:
                print(
                    f"Minimized bytes: {report.original_size_bytes} -> {report.minimized_size_bytes} "
                    f"(reduction={report.reduction_ratio:.1%}, steps={report.minimizer_steps})"
                )
                print(f"Counterexample :\n{report.minimized_input.strip()}")
                print(f"Oracle Output  : {report.oracle_output!r}")
                print(f"Optimal Output : {report.optimal_output!r}")
                if report.optimal_stderr:
                    print(f"Stderr         : {report.optimal_stderr[:300]}")
            else:
                print(
                    f"Tests passed   : {report.tests_run} (filtered={report.invalid_tests_filtered}, "
                    f"worst_case_ms={report.worst_case_elapsed_ms})"
                )

        if telemetry.unified_diff:
            print("\n--- Repair Diff ---")
            print(telemetry.unified_diff.strip())

        if telemetry.final_code:
            print("\n--- Final Verified C++20 Code ---")
            print(telemetry.final_code)

        print("\n--- Rate Limit Telemetry ---")
        print(json.dumps(telemetry.rate_limit_stats, indent=2))

    return 0 if telemetry.final_verdict.value == "AC" else 1


if __name__ == "__main__":
    raise SystemExit(main())
