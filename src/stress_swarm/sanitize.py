"""Deterministic markdown code-fence stripping and source normalization utilities."""

from __future__ import annotations

import re

_FENCE_BLOCK_RE = re.compile(
    r"(?m)^[ \t]*```([a-zA-Z0-9_+#.-]*)[ \t]*\n(.*?)^[ \t]*```[ \t]*$",
    re.DOTALL,
)
_OPENING_FENCE_RE = re.compile(r"^[ \t]*```[a-zA-Z0-9_+#.-]*[ \t]*\n?")
_CLOSING_FENCE_RE = re.compile(r"\n?[ \t]*```[ \t]*$")

_LANGUAGE_ALIASES: dict[str, set[str]] = {
    "cpp": {"cpp", "c++", "cc", "cxx", "cpp20", "c++20"},
    "python": {"python", "py", "python3", "py3", "python312"},
    "json": {"json", "json5"},
}


def _normalize_newlines(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _matches_language(tag: str, preferred_language: str | None) -> bool:
    if not preferred_language:
        return True
    lang_norm = preferred_language.strip().lower()
    tag_norm = tag.strip().lower()
    if not tag_norm:
        return True
    for group in _LANGUAGE_ALIASES.values():
        if lang_norm in group:
            return tag_norm in group
    return tag_norm == lang_norm


def extract_fenced_blocks(text: str) -> list[tuple[str, str]]:
    """Extract all ``(language_tag, code_body)`` fenced markdown blocks from text."""
    normalized = _normalize_newlines(text)
    return [(match.group(1).strip(), match.group(2).strip("\n")) for match in _FENCE_BLOCK_RE.finditer(normalized)]


def strip_code_fences(text: str, preferred_language: str | None = None) -> str:
    """Deterministically strip markdown code fences and surrounding LLM prose.

    Behavior:
    - Normalizes CRLF line endings and strips UTF-8 BOM.
    - Never strips HTML-like angle brackets so C++ headers (``#include <bits/stdc++.h>``)
      and template syntax (``vector<long long>``) are preserved verbatim.
    - If one or more closed markdown code fences exist, selects the matching block
      for ``preferred_language`` (or the longest block when multiple exist).
    - If an unclosed leading fence exists (e.g. truncated LLM stream), strips the
      opening fence line cleanly.
    - If no fences exist, returns stripped source text unchanged.
    """
    if not text:
        return ""

    normalized = _normalize_newlines(text).strip()
    if not normalized:
        return ""

    blocks = extract_fenced_blocks(normalized)
    if blocks:
        if preferred_language:
            matching = [(tag, body) for tag, body in blocks if tag and _matches_language(tag, preferred_language)]
            if matching:
                return max(matching, key=lambda item: len(item[1]))[1].strip()
        return max(blocks, key=lambda item: len(item[1]))[1].strip()

    # Fallback for unclosed fence or edge-case inline fences
    if normalized.lstrip().startswith("```"):
        stripped = _OPENING_FENCE_RE.sub("", normalized.lstrip(), count=1)
        stripped = _CLOSING_FENCE_RE.sub("", stripped)
        return stripped.strip()

    return normalized
