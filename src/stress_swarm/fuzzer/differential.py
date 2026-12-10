"""Differential stress-testing engine: Validator -> BruteForce vs. Optimal + WorstCase TLE."""

from __future__ import annotations

from collections.abc import Sequence

from stress_swarm.config import SwarmSettings, get_settings
from stress_swarm.fuzzer.minimizer import CounterexampleMinimizer
from stress_swarm.sandbox.runner import DockerSandbox, SandboxSession
from stress_swarm.schemas import CounterexampleReport, ExecutionResult, Language, Verdict


def normalize_output(text: str) -> str:
    """Normalize competitive-programming stdout for whitespace-insensitive line comparison."""
    lines = [" ".join(line.split()) for line in text.replace("\r\n", "\n").splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    while lines and lines[0] == "":
        lines.pop(0)
    return "\n".join(lines)


def outputs_match(expected: str, actual: str) -> bool:
    """Return True when oracle and optimal solver outputs agree after standard judge normalization."""
    return normalize_output(expected) == normalize_output(actual)


class DifferentialFuzzer:
    """Runs Validator -> Oracle vs. Optimal differential checks and Worst-Case TLE inside Docker."""

    def __init__(
        self,
        sandbox: DockerSandbox | None = None,
        settings: SwarmSettings | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._sandbox = sandbox or DockerSandbox(settings=self._settings)

    def _compile_or_stage_solver(
        self,
        sess: SandboxSession,
        *,
        name: str,
        code: str,
        language: Language,
        dual: bool,
    ) -> tuple[str | None, str | None, ExecutionResult]:
        """Compile C++20 (sanitizer and/or O2) or stage Python 3.12 script inside sandbox."""
        if language == Language.CPP20:
            if dual:
                (asan_bin, asan_comp), (o2_bin, o2_comp) = sess.compile_cpp_dual(name, code)
                if not asan_comp.ok:
                    return None, None, asan_comp
                if not o2_comp.ok:
                    return None, None, o2_comp
                return asan_bin, o2_bin, o2_comp
            o2_bin, o2_comp = sess.compile_cpp(name, code, profile="o2")
            if not o2_comp.ok:
                return None, None, o2_comp
            return None, o2_bin, o2_comp

        py_path = sess.stage_python(f"{name}.py", code)
        return None, py_path, ExecutionResult(verdict=Verdict.AC, exit_code=0)

    def _run_solver(
        self,
        sess: SandboxSession,
        *,
        binary_or_script: str,
        language: Language,
        stdin_data: str,
        timeout_ms: int,
        profile: str | None = None,
    ) -> ExecutionResult:
        if language == Language.CPP20:
            return sess.run_binary(
                binary_or_script,
                stdin_data=stdin_data,
                timeout_ms=timeout_ms,
                profile="sanitizer" if profile == "sanitizer" else "o2",
            )
        return sess.run_python_staged(
            binary_or_script,
            stdin_data=stdin_data,
            timeout_ms=timeout_ms,
        )

    def _validate_input(
        self,
        sess: SandboxSession,
        validator_path: str | None,
        test_input: str,
    ) -> bool:
        if not validator_path:
            return bool(test_input.strip())
        res = sess.run_python_staged(validator_path, stdin_data=test_input, timeout_ms=1000)
        return res.ok

    def run(
        self,
        *,
        oracle_code: str,
        optimal_code: str,
        validator_code: str | None = None,
        random_generator_code: str | None = None,
        worst_case_generator_code: str | None = None,
        seed_tests: Sequence[str] = (),
        oracle_language: Language = Language.CPP20,
        optimal_language: Language = Language.CPP20,
        num_random_tests: int = 30,
        num_worst_case_tests: int = 3,
        time_limit_ms: int | None = None,
        minimize_counterexample: bool = True,
        max_minimizer_evals: int = 80,
    ) -> CounterexampleReport:
        """Execute full differential and worst-case stress testing inside Docker."""
        effective_tl_ms = time_limit_ms or self._settings.sandbox_time_limit_ms

        with self._sandbox.session() as sess:
            opt_asan, opt_o2, opt_comp = self._compile_or_stage_solver(
                sess,
                name="optimal",
                code=optimal_code,
                language=optimal_language,
                dual=(optimal_language == Language.CPP20),
            )
            if not opt_comp.ok:
                return CounterexampleReport(
                    found=True,
                    verdict=Verdict.CE,
                    failure_category="compile_error",
                    optimal_stderr=opt_comp.stderr,
                )

            _, oracle_target, oracle_comp = self._compile_or_stage_solver(
                sess,
                name="oracle",
                code=oracle_code,
                language=oracle_language,
                dual=False,
            )
            if not oracle_comp.ok or oracle_target is None:
                return CounterexampleReport(
                    found=True,
                    verdict=Verdict.ERROR,
                    failure_category="oracle_compile_error",
                    optimal_stderr=oracle_comp.stderr,
                )

            validator_path = (
                sess.stage_python("validator.py", validator_code) if validator_code else None
            )
            rand_gen_path = (
                sess.stage_python("random_generator.py", random_generator_code)
                if random_generator_code
                else None
            )
            worst_gen_path = (
                sess.stage_python("worst_case_generator.py", worst_case_generator_code)
                if worst_case_generator_code
                else None
            )

            # Collect candidate test cases (static edge cases + randomized generator outputs)
            candidate_tests: list[str] = list(seed_tests)
            invalid_filtered = 0

            if rand_gen_path:
                for seed in range(1, num_random_tests + 1):
                    gen_res = sess.run_python_staged(
                        rand_gen_path,
                        args=[str(seed)],
                        timeout_ms=1500,
                    )
                    if gen_res.ok and gen_res.stdout.strip():
                        candidate_tests.append(gen_res.stdout)

            tests_run = 0
            primary_correctness_bin = opt_asan or opt_o2
            assert primary_correctness_bin is not None
            assert opt_o2 is not None
            correctness_profile = "sanitizer" if opt_asan is not None else "o2"

            for test_input in candidate_tests:
                if not self._validate_input(sess, validator_path, test_input):
                    invalid_filtered += 1
                    continue

                tests_run += 1
                opt_res = self._run_solver(
                    sess,
                    binary_or_script=primary_correctness_bin,
                    language=optimal_language,
                    stdin_data=test_input,
                    timeout_ms=max(effective_tl_ms * 2, 2000),
                    profile=correctness_profile,
                )

                if opt_res.verdict in (Verdict.ASAN_UBSAN, Verdict.RE, Verdict.MLE, Verdict.TLE):
                    oracle_res = self._run_solver(
                        sess,
                        binary_or_script=oracle_target,
                        language=oracle_language,
                        stdin_data=test_input,
                        timeout_ms=effective_tl_ms,
                    )
                    minimized = test_input
                    steps = 0
                    if minimize_counterexample and opt_res.verdict != Verdict.TLE:
                        expected_verdict = opt_res.verdict

                        def _is_valid(cand: str) -> bool:
                            return self._validate_input(sess, validator_path, cand)

                        def _repro_crash(
                            cand: str,
                            target_verdict: Verdict = expected_verdict,
                        ) -> bool:
                            r = self._run_solver(
                                sess,
                                binary_or_script=primary_correctness_bin,
                                language=optimal_language,
                                stdin_data=cand,
                                timeout_ms=max(effective_tl_ms * 2, 2000),
                                profile=correctness_profile,
                            )
                            return r.verdict == target_verdict

                        min_res = CounterexampleMinimizer(
                            _is_valid,
                            _repro_crash,
                            max_evaluations=max_minimizer_evals,
                        ).minimize(test_input)
                        minimized = min_res.minimized_input
                        steps = min_res.steps
                        opt_res = self._run_solver(
                            sess,
                            binary_or_script=primary_correctness_bin,
                            language=optimal_language,
                            stdin_data=minimized,
                            timeout_ms=max(effective_tl_ms * 2, 2000),
                            profile=correctness_profile,
                        )
                        oracle_res = self._run_solver(
                            sess,
                            binary_or_script=oracle_target,
                            language=oracle_language,
                            stdin_data=minimized,
                            timeout_ms=effective_tl_ms,
                        )

                    category = {
                        Verdict.ASAN_UBSAN: "sanitizer_ub",
                        Verdict.TLE: "time_limit_exceeded",
                        Verdict.MLE: "memory_limit_exceeded",
                    }.get(opt_res.verdict, "runtime_error")
                    return CounterexampleReport(
                        found=True,
                        verdict=opt_res.verdict,
                        failure_category=category,
                        original_input=test_input,
                        minimized_input=minimized,
                        oracle_output=oracle_res.stdout if oracle_res.ok else "",
                        optimal_output=opt_res.stdout,
                        optimal_stderr=opt_res.sanitizer_summary or opt_res.stderr,
                        elapsed_ms=opt_res.elapsed_ms,
                        minimizer_steps=steps,
                        tests_run=tests_run,
                        invalid_tests_filtered=invalid_filtered,
                    )

                # Compare against BruteForceOracle
                oracle_res = self._run_solver(
                    sess,
                    binary_or_script=oracle_target,
                    language=oracle_language,
                    stdin_data=test_input,
                    timeout_ms=effective_tl_ms,
                )
                if not oracle_res.ok:
                    # Skip tests too big/invalid for the brute-force oracle
                    continue

                if not outputs_match(oracle_res.stdout, opt_res.stdout):
                    minimized = test_input
                    steps = 0
                    final_oracle_out = oracle_res.stdout
                    final_opt_out = opt_res.stdout
                    final_opt_err = opt_res.stderr
                    final_elapsed = opt_res.elapsed_ms

                    if minimize_counterexample:

                        def _is_valid_wa(cand: str) -> bool:
                            return self._validate_input(sess, validator_path, cand)

                        def _repro_wa(cand: str) -> bool:
                            o_r = self._run_solver(
                                sess,
                                binary_or_script=oracle_target,
                                language=oracle_language,
                                stdin_data=cand,
                                timeout_ms=effective_tl_ms,
                            )
                            if not o_r.ok:
                                return False
                            p_r = self._run_solver(
                                sess,
                                binary_or_script=primary_correctness_bin,
                                language=optimal_language,
                                stdin_data=cand,
                                timeout_ms=max(effective_tl_ms * 2, 2000),
                                profile=correctness_profile,
                            )
                            if not p_r.ok:
                                return True
                            return not outputs_match(o_r.stdout, p_r.stdout)

                        min_res = CounterexampleMinimizer(
                            _is_valid_wa,
                            _repro_wa,
                            max_evaluations=max_minimizer_evals,
                        ).minimize(test_input)
                        minimized = min_res.minimized_input
                        steps = min_res.steps
                        o_final = self._run_solver(
                            sess,
                            binary_or_script=oracle_target,
                            language=oracle_language,
                            stdin_data=minimized,
                            timeout_ms=effective_tl_ms,
                        )
                        p_final = self._run_solver(
                            sess,
                            binary_or_script=primary_correctness_bin,
                            language=optimal_language,
                            stdin_data=minimized,
                            timeout_ms=max(effective_tl_ms * 2, 2000),
                            profile=correctness_profile,
                        )
                        final_oracle_out = o_final.stdout
                        final_opt_out = p_final.stdout
                        final_opt_err = p_final.stderr
                        final_elapsed = p_final.elapsed_ms

                    return CounterexampleReport(
                        found=True,
                        verdict=Verdict.WA,
                        failure_category="wrong_answer",
                        original_input=test_input,
                        minimized_input=minimized,
                        oracle_output=final_oracle_out.strip(),
                        optimal_output=final_opt_out.strip(),
                        optimal_stderr=final_opt_err,
                        elapsed_ms=final_elapsed,
                        minimizer_steps=steps,
                        tests_run=tests_run,
                        invalid_tests_filtered=invalid_filtered,
                    )

            # Worst-case stress tests against -O2 binary for TLE & sanitizer overflow checks
            max_worst_ms: float | None = None
            if worst_gen_path:
                for seed in range(1, num_worst_case_tests + 1):
                    wg_res = sess.run_python_staged(
                        worst_gen_path,
                        args=[str(seed)],
                        timeout_ms=3000,
                    )
                    if not wg_res.ok or not wg_res.stdout.strip():
                        continue
                    wc_input = wg_res.stdout
                    if not self._validate_input(sess, validator_path, wc_input):
                        invalid_filtered += 1
                        continue

                    tests_run += 1
                    o2_res = self._run_solver(
                        sess,
                        binary_or_script=opt_o2,
                        language=optimal_language,
                        stdin_data=wc_input,
                        timeout_ms=effective_tl_ms,
                        profile="o2",
                    )
                    max_worst_ms = max(max_worst_ms or 0.0, o2_res.elapsed_ms)
                    if not o2_res.ok:
                        category = (
                            "time_limit_exceeded"
                            if o2_res.verdict == Verdict.TLE
                            else "runtime_error"
                        )
                        preview = wc_input if len(wc_input) <= 1024 else f"{wc_input[:1024]}\n...[truncated]"
                        return CounterexampleReport(
                            found=True,
                            verdict=o2_res.verdict,
                            failure_category=category,
                            original_input=preview,
                            minimized_input=preview,
                            optimal_output=o2_res.stdout,
                            optimal_stderr=o2_res.stderr,
                            elapsed_ms=o2_res.elapsed_ms,
                            tests_run=tests_run,
                            invalid_tests_filtered=invalid_filtered,
                            worst_case_elapsed_ms=o2_res.elapsed_ms,
                        )

                    # Also run ASan/UBSan binary on worst-case input (with 2x TL headroom) to catch 32-bit overflow
                    if opt_asan is not None:
                        asan_wc = self._run_solver(
                            sess,
                            binary_or_script=opt_asan,
                            language=optimal_language,
                            stdin_data=wc_input,
                            timeout_ms=max(effective_tl_ms * 2, 2000),
                            profile="sanitizer",
                        )
                        if asan_wc.verdict == Verdict.ASAN_UBSAN:
                            preview = (
                                wc_input
                                if len(wc_input) <= 1024
                                else f"{wc_input[:1024]}\n...[truncated]"
                            )
                            return CounterexampleReport(
                                found=True,
                                verdict=Verdict.ASAN_UBSAN,
                                failure_category="sanitizer_ub",
                                original_input=preview,
                                minimized_input=preview,
                                optimal_output=asan_wc.stdout,
                                optimal_stderr=asan_wc.sanitizer_summary or asan_wc.stderr,
                                elapsed_ms=asan_wc.elapsed_ms,
                                tests_run=tests_run,
                                invalid_tests_filtered=invalid_filtered,
                                worst_case_elapsed_ms=o2_res.elapsed_ms,
                            )

            return CounterexampleReport(
                found=False,
                verdict=Verdict.AC,
                tests_run=tests_run,
                invalid_tests_filtered=invalid_filtered,
                worst_case_elapsed_ms=max_worst_ms,
            )
