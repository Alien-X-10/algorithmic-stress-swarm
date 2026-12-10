"""Differential fuzzing, worst-case TLE verification, and counterexample minimization."""

from stress_swarm.fuzzer.differential import (
    DifferentialFuzzer,
    outputs_match,
)
from stress_swarm.fuzzer.minimizer import (
    CounterexampleMinimizer,
    MinimizationResult,
)

__all__ = [
    "CounterexampleMinimizer",
    "DifferentialFuzzer",
    "MinimizationResult",
    "outputs_match",
]
