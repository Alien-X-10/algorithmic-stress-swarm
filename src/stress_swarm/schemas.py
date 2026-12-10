"""Pydantic v2 structured output schemas for the Algorithmic Stress-Test Swarm."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, computed_field


class Language(StrEnum):
    """Supported execution languages inside the hardened Docker sandbox."""

    CPP20 = "cpp20"
    PYTHON312 = "python312"


class Verdict(StrEnum):
    """Execution and verification verdict codes."""

    AC = "AC"
    WA = "WA"
    TLE = "TLE"
    MLE = "MLE"
    RE = "RE"
    CE = "CE"
    ASAN_UBSAN = "ASAN_UBSAN"
    INVALID_TEST = "INVALID_TEST"
    ERROR = "ERROR"


class MathAnalysis(BaseModel):
    """Structured discrete-math problem reduction produced by MathReducerAgent."""

    problem_summary: str = Field(
        ...,
        min_length=1,
        description="Concise restatement of the algorithmic problem and I/O contract.",
    )
    input_constraints: list[str] = Field(
        default_factory=list,
        description="Formal domain bounds on N, M, values, graph sizes, and queries.",
    )
    invariants: list[str] = Field(
        default_factory=list,
        description="Key algebraic, parity, monotonicity, or exchange-argument invariants.",
    )
    recurrences_or_observations: list[str] = Field(
        default_factory=list,
        description="DP recurrences, greedy proofs, or graph/number-theory lemmas.",
    )
    target_time_complexity: str = Field(
        ...,
        description="Required asymptotic time complexity (e.g. 'O(N log N)').",
    )
    target_space_complexity: str = Field(
        default="O(N)",
        description="Required asymptotic auxiliary space complexity.",
    )
    edge_case_catalog: list[str] = Field(
        default_factory=list,
        description="Boundary cases: N=0/1, negative/zero values, overflow, cycles, duplicates.",
    )
    algorithmic_strategy: str = Field(
        ...,
        description="Recommended optimal algorithm and data structures.",
    )
    brute_force_strategy: str = Field(
        ...,
        description="Simple O(2^N) / O(N^2) / O(N!) reference oracle strategy for small inputs.",
    )


class ExecutionResult(BaseModel):
    """Result of compiling or executing a solver inside the Docker sandbox."""

    verdict: Verdict
    exit_code: int
    stdout: str = ""
    stderr: str = ""
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    memory_kb: int | None = Field(default=None, ge=0)
    timed_out: bool = False
    sanitizer_triggered: bool = False
    sanitizer_summary: str = ""

    @computed_field
    @property
    def ok(self) -> bool:
        """True when execution exited cleanly without timeout or sanitizer fault."""
        return self.verdict == Verdict.AC and self.exit_code == 0 and not self.timed_out


class CounterexampleReport(BaseModel):
    """Minimized differential or worst-case failure report passed to RepairAgent."""

    found: bool
    verdict: Verdict
    failure_category: str = Field(
        default="",
        description="e.g. 'wrong_answer', 'sanitizer_ub', 'time_limit_exceeded', 'compile_error'.",
    )
    original_input: str = ""
    minimized_input: str = ""
    oracle_output: str = ""
    optimal_output: str = ""
    optimal_stderr: str = ""
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    minimizer_steps: int = Field(default=0, ge=0)
    tests_run: int = Field(default=0, ge=0)
    invalid_tests_filtered: int = Field(default=0, ge=0)
    worst_case_elapsed_ms: float | None = Field(default=None, ge=0.0)

    @computed_field
    @property
    def original_size_bytes(self) -> int:
        return len(self.original_input.encode("utf-8"))

    @computed_field
    @property
    def minimized_size_bytes(self) -> int:
        return len(self.minimized_input.encode("utf-8"))

    @computed_field
    @property
    def reduction_ratio(self) -> float:
        orig = self.original_size_bytes
        if orig == 0:
            return 0.0
        return round(1.0 - (self.minimized_size_bytes / orig), 4)


class CodeArtifact(BaseModel):
    """Synthesized code artifact from an oracle, optimal solver, or generator agent."""

    language: Language = Language.CPP20
    code: str = Field(..., min_length=1)
    explanation: str = ""


class AntiTestBundle(BaseModel):
    """Synthesized validator, randomized generator, worst-case generator, and static edge tests."""

    validator_py: str = Field(..., min_length=1)
    random_generator_py: str = Field(..., min_length=1)
    worst_case_generator_py: str = Field(..., min_length=1)
    edge_cases: list[str] = Field(default_factory=list)


class RepairPatch(BaseModel):
    """Structured repair output emitted by RepairAgent."""

    diagnosis: str = Field(..., min_length=1)
    root_cause: str = Field(..., min_length=1)
    fixed_code: str = Field(..., min_length=1)
    language: Language = Language.CPP20


class SwarmTelemetry(BaseModel):
    """End-to-end telemetry summary for a single swarm invocation."""

    problem_id: str = "ad-hoc"
    status: str = "completed"
    final_verdict: Verdict = Verdict.ERROR
    iterations_used: int = Field(default=0, ge=0)
    models_used: dict[str, str] = Field(default_factory=dict)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0, le=0.0)
    wall_time_ms: float = Field(default=0.0, ge=0.0)
    rate_limit_stats: dict[str, Any] = Field(default_factory=dict)
    circuit_breaker_stats: dict[str, Any] = Field(default_factory=dict)
    counterexample_history: list[CounterexampleReport] = Field(default_factory=list)
    final_code: str = ""
    unified_diff: str = ""
