"""Delta-debugging (ddmin) and integer-shrinking counterexample minimizer."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

_INT_TOKEN_RE = re.compile(r"^-?\d+$")


@dataclass(frozen=True)
class MinimizationResult:
    """Result returned after shrinking a failing counterexample."""

    original_input: str
    minimized_input: str
    steps: int
    evaluations: int


def _sync_leading_count(text: str, new_count: int) -> str | None:
    """If the first whitespace-separated token is a positive int, update it to ``new_count``."""
    lines = text.splitlines()
    if not lines:
        return None
    first_tokens = lines[0].split()
    if not first_tokens or not _INT_TOKEN_RE.match(first_tokens[0]):
        return None
    first_tokens[0] = str(new_count)
    updated_first = " ".join(first_tokens)
    return "\n".join([updated_first, *lines[1:]]) + ("\n" if text.endswith("\n") else "")


def _format_lines(lines: list[str], trailing_newline: bool) -> str:
    body = "\n".join(lines)
    if trailing_newline and body and not body.endswith("\n"):
        return f"{body}\n"
    return body


class CounterexampleMinimizer:
    """Shrinks failing algorithmic test inputs via ddmin and binary integer shrinking."""

    def __init__(
        self,
        is_valid_fn: Callable[[str], bool],
        reproduces_failure_fn: Callable[[str], bool],
        *,
        max_evaluations: int = 120,
    ) -> None:
        self._is_valid = is_valid_fn
        self._reproduces = reproduces_failure_fn
        self._max_evaluations = max(1, max_evaluations)
        self._memo: dict[str, bool] = {}
        self._evals = 0

    def _check(self, candidate: str) -> bool:
        if candidate in self._memo:
            return self._memo[candidate]
        if self._evals >= self._max_evaluations:
            return False
        self._evals += 1
        ok = bool(self._is_valid(candidate) and self._reproduces(candidate))
        self._memo[candidate] = ok
        return ok

    def _budget_remaining(self) -> bool:
        return self._evals < self._max_evaluations

    def _ddmin_sequence(
        self,
        items: list[str],
        render_fn: Callable[[list[str]], list[str]],
        current_best: str,
    ) -> tuple[list[str], str, int]:
        """Run Zeller-Hildebrandt ddmin over an abstract sequence of items."""
        steps = 0
        seq = list(items)
        n = 2

        while len(seq) > 1 and self._budget_remaining():
            chunk_size = max(1, len(seq) // n)
            reduced = False
            boundaries = [
                (i, min(i + chunk_size, len(seq)))
                for i in range(0, len(seq), chunk_size)
            ]

            # Try complements first (removing one chunk at a time)
            for start, end in boundaries:
                if not self._budget_remaining():
                    break
                candidate_items = seq[:start] + seq[end:]
                if not candidate_items:
                    continue
                for rendered in render_fn(candidate_items):
                    if not self._budget_remaining():
                        break
                    if len(rendered) < len(current_best) and self._check(rendered):
                        seq = candidate_items
                        current_best = rendered
                        steps += 1
                        n = max(n - 1, 2)
                        reduced = True
                        break
                if reduced:
                    break

            if reduced:
                continue

            # Try individual chunks when len(boundaries) > 2
            if n > 2:
                for start, end in boundaries:
                    if not self._budget_remaining():
                        break
                    candidate_items = seq[start:end]
                    if len(candidate_items) >= len(seq):
                        continue
                    for rendered in render_fn(candidate_items):
                        if not self._budget_remaining():
                            break
                        if len(rendered) < len(current_best) and self._check(rendered):
                            seq = candidate_items
                            current_best = rendered
                            steps += 1
                            n = 2
                            reduced = True
                            break
                    if reduced:
                        break
                if reduced:
                    continue

            if n >= len(seq):
                break
            n = min(n * 2, len(seq))

        return seq, current_best, steps

    def _shrink_lines(self, text: str) -> tuple[str, int]:
        """Shrink multi-line inputs via ddmin, with optional header-count synchronization."""
        lines = text.splitlines()
        if len(lines) <= 1:
            return text, 0

        trailing = text.endswith("\n")
        total_steps = 0

        # 1. Try raw line ddmin (handles inputs without an explicit line-count header)
        _, best, s1 = self._ddmin_sequence(
            lines,
            lambda sub: [_format_lines(sub, trailing)],
            text,
        )
        total_steps += s1

        # 2. Try body-line ddmin while syncing leading N on line 0
        best_lines = best.splitlines()
        if len(best_lines) >= 3:
            header = best_lines[0]
            body = best_lines[1:]

            def render_with_synced_header(sub_body: list[str]) -> list[str]:
                raw = _format_lines([header, *sub_body], trailing)
                synced = _sync_leading_count(raw, len(sub_body))
                return [synced] if synced else [raw]

            _, best, s2 = self._ddmin_sequence(body, render_with_synced_header, best)
            total_steps += s2

        return best, total_steps

    def _shrink_line_tokens(self, text: str) -> tuple[str, int]:
        """Shrink space-separated tokens inside long lines (e.g. array elements)."""
        lines = text.splitlines()
        if not lines:
            return text, 0

        trailing = text.endswith("\n")
        current = text
        total_steps = 0

        for idx in range(len(lines)):
            if not self._budget_remaining():
                break
            cur_lines = current.splitlines()
            tokens = cur_lines[idx].split()
            if len(tokens) <= 1:
                continue

            def render_tokens(
                sub_tokens: list[str],
                *,
                line_idx: int = idx,
                snapshot_lines: list[str] = cur_lines,
            ) -> list[str]:
                updated = list(snapshot_lines)
                updated[line_idx] = " ".join(sub_tokens)
                raw = _format_lines(updated, trailing)
                candidates = [raw]
                if line_idx > 0:
                    synced = _sync_leading_count(raw, len(sub_tokens))
                    if synced and synced != raw:
                        candidates.insert(0, synced)
                return candidates

            _, new_current, steps = self._ddmin_sequence(tokens, render_tokens, current)
            if steps > 0:
                current = new_current
                total_steps += steps

        return current, total_steps

    def _shrink_positions(
        self,
        token_grid: list[list[str]],
        positions: list[tuple[int, int]],
        trailing: bool,
        current: str,
    ) -> tuple[str, int]:
        """Shrink one or more coupled integer positions simultaneously toward 0 / +-1."""
        val = int(token_grid[positions[0][0]][positions[0][1]])
        if val in (0, 1, -1):
            return current, 0

        steps = 0

        def try_val(v: int) -> str | None:
            saved = [token_grid[r][c] for r, c in positions]
            for r, c in positions:
                token_grid[r][c] = str(v)
            cand = _format_lines([" ".join(r) for r in token_grid], trailing)
            if self._check(cand):
                return cand
            for (r, c), old in zip(positions, saved, strict=True):
                token_grid[r][c] = old
            return None

        quick_targets = [0, 1] if val > 0 else [0, -1]
        for qt in quick_targets:
            if not self._budget_remaining():
                break
            cand = try_val(qt)
            if cand is not None:
                return cand, 1

        low = 0
        high = val
        while abs(high - low) > 1 and self._budget_remaining():
            mid = low + (high - low) // 2 if high > low else low - (low - high) // 2
            if mid in (high, low):
                break
            cand = try_val(mid)
            if cand is not None:
                current = cand
                high = mid
                steps += 1
            else:
                low = mid

        return current, steps

    def _shrink_integers(self, text: str) -> tuple[str, int]:
        """Binary-search coupled equal integers and individual integer tokens toward 0 / +-1."""
        lines = text.splitlines()
        if not lines:
            return text, 0

        trailing = text.endswith("\n")
        token_grid = [line.split() for line in lines]
        current = _format_lines([" ".join(row) for row in token_grid], trailing)
        steps = 0

        # Pass 1: Coupled equal-value groups (e.g. duplicate values or self-loops u == v)
        value_positions: dict[int, list[tuple[int, int]]] = {}
        for r_idx, row in enumerate(token_grid):
            for c_idx, tok in enumerate(row):
                if _INT_TOKEN_RE.match(tok):
                    val = int(tok)
                    if val not in (0, 1, -1):
                        value_positions.setdefault(val, []).append((r_idx, c_idx))

        for positions in value_positions.values():
            if len(positions) < 2 or not self._budget_remaining():
                continue
            current, delta_steps = self._shrink_positions(token_grid, positions, trailing, current)
            steps += delta_steps

        # Pass 2: Individual integer tokens
        for r_idx, row in enumerate(token_grid):
            for c_idx, tok in enumerate(row):
                if not self._budget_remaining():
                    return current, steps
                if not _INT_TOKEN_RE.match(tok):
                    continue
                current, delta_steps = self._shrink_positions(
                    token_grid, [(r_idx, c_idx)], trailing, current
                )
                steps += delta_steps

        return current, steps

    def minimize(self, failing_input: str) -> MinimizationResult:
        """Minimize a failing input via multi-pass line ddmin, token ddmin, and integer shrinking."""
        self._memo = {failing_input: True}
        self._evals = 0

        current = failing_input
        total_steps = 0

        current, s1 = self._shrink_lines(current)
        total_steps += s1

        current, s2 = self._shrink_line_tokens(current)
        total_steps += s2

        current, s3 = self._shrink_integers(current)
        total_steps += s3

        return MinimizationResult(
            original_input=failing_input,
            minimized_input=current,
            steps=total_steps,
            evaluations=self._evals,
        )
