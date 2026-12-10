"""Aggregates JSONL ablation benchmark logs into Markdown tables."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ModeAggregate:
    """Summary metrics computed across benchmark records for a single ablation mode."""

    mode: str
    total_problems: int
    solved_count: int
    official_passed: int
    official_total: int
    caught_count: int
    recovered_count: int
    shrink_ratios: list[float]
    iterations: list[int]
    wall_times_ms: list[float]
    total_cost_usd: float
    verdict_counts: dict[str, int]

    @property
    def pass_at_1_pct(self) -> float:
        return (100.0 * self.solved_count / self.total_problems) if self.total_problems else 0.0

    @property
    def test_case_acc_pct(self) -> float:
        return (100.0 * self.official_passed / self.official_total) if self.official_total else 0.0

    @property
    def catch_rate_pct(self) -> float:
        return (100.0 * self.caught_count / self.total_problems) if self.total_problems else 0.0

    @property
    def repair_recovery_pct(self) -> float:
        return (100.0 * self.recovered_count / self.caught_count) if self.caught_count else 0.0

    @property
    def avg_shrink_pct(self) -> float:
        return (
            100.0 * sum(self.shrink_ratios) / len(self.shrink_ratios)
            if self.shrink_ratios
            else 0.0
        )

    @property
    def avg_iterations(self) -> float:
        return (sum(self.iterations) / len(self.iterations)) if self.iterations else 0.0

    @property
    def avg_wall_seconds(self) -> float:
        return (
            (sum(self.wall_times_ms) / len(self.wall_times_ms)) / 1000.0
            if self.wall_times_ms
            else 0.0
        )


def load_jsonl_records(paths: list[Path]) -> list[dict[str, Any]]:
    """Load all benchmark JSONL lines across one or more files (deduping by mode+problem_id)."""
    latest: dict[tuple[str, str], dict[str, Any]] = {}
    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                latest[(str(row["mode"]), str(row["problem_id"]))] = row
    return list(latest.values())


def aggregate_records(records: list[dict[str, Any]]) -> list[ModeAggregate]:
    """Group benchmark rows by ablation mode and compute summary metrics."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        grouped[str(row["mode"])].append(row)

    preferred_order = ["single_shot", "swarm_no_minimizer", "full_swarm"]
    ordered_modes = [m for m in preferred_order if m in grouped] + [
        m for m in sorted(grouped) if m not in preferred_order
    ]

    aggregates: list[ModeAggregate] = []
    for mode in ordered_modes:
        rows = grouped[mode]
        verdict_counts: dict[str, int] = defaultdict(int)
        shrink_ratios: list[float] = []
        iterations: list[int] = []
        wall_times_ms: list[float] = []
        solved_count = 0
        official_passed = 0
        official_total = 0
        caught_count = 0
        recovered_count = 0
        total_cost = 0.0

        for r in rows:
            verdict = str(r.get("verdict", "ERROR"))
            verdict_counts[verdict] += 1
            if r.get("solved"):
                solved_count += 1
            official_passed += int(r.get("official_passed", 0))
            official_total += int(r.get("official_total", 0))
            if r.get("caught_bug_internally"):
                caught_count += 1
                shrink = float(r.get("avg_minimizer_reduction", 0.0))
                if shrink > 0:
                    shrink_ratios.append(shrink)
            if r.get("recovered_after_catch"):
                recovered_count += 1
            iterations.append(int(r.get("iterations_used", 1)))
            wall_times_ms.append(float(r.get("wall_time_ms", 0.0)))
            total_cost += float(r.get("estimated_cost_usd", 0.0))

        aggregates.append(
            ModeAggregate(
                mode=mode,
                total_problems=len(rows),
                solved_count=solved_count,
                official_passed=official_passed,
                official_total=official_total,
                caught_count=caught_count,
                recovered_count=recovered_count,
                shrink_ratios=shrink_ratios,
                iterations=iterations,
                wall_times_ms=wall_times_ms,
                total_cost_usd=total_cost,
                verdict_counts=dict(sorted(verdict_counts.items())),
            )
        )
    return aggregates


def render_markdown_report(records: list[dict[str, Any]]) -> str:
    """Render aggregated benchmark telemetry as a GitHub-Flavored Markdown report."""
    aggregates = aggregate_records(records)
    if not aggregates:
        return "# Ablation Evaluation Report\n\nNo benchmark records found.\n"

    lines = [
        "# Algorithmic Stress-Test Swarm - Ablation Report",
        "",
        "## Summary Table",
        "",
        "| Mode | N | Pass@1 | Test-Case Acc | Internal Catch Rate | Repair Recovery | Avg Shrink | Avg Iters | Avg Latency | Cost (USD) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for agg in aggregates:
        lines.append(
            f"| `{agg.mode}` | {agg.total_problems} | "
            f"{agg.pass_at_1_pct:.1f}% ({agg.solved_count}/{agg.total_problems}) | "
            f"{agg.test_case_acc_pct:.1f}% | "
            f"{agg.catch_rate_pct:.1f}% | "
            f"{agg.repair_recovery_pct:.1f}% | "
            f"{agg.avg_shrink_pct:.1f}% | "
            f"{agg.avg_iterations:.2f} | "
            f"{agg.avg_wall_seconds:.2f}s | "
            f"${agg.total_cost_usd:.2f} |"
        )

    lines.extend(["", "## Verdict Breakdown", ""])
    lines.append("| Mode | Verdicts |")
    lines.append("| :--- | :--- |")
    for agg in aggregates:
        verdict_str = ", ".join(f"`{k}`: {v}" for k, v in agg.verdict_counts.items())
        lines.append(f"| `{agg.mode}` | {verdict_str} |")

    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate JSONL ablation logs into Markdown tables."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        type=Path,
        default=[Path("benchmarks/results/ablation.jsonl")],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional Markdown file path to write the report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    records = load_jsonl_records(args.input)
    md = render_markdown_report(records)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(md, encoding="utf-8")
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
