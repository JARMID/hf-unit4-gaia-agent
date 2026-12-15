"""Strict GAIA Unit 4 exact-match answer normalization."""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation

_FINAL_ANSWER_RE = re.compile(r"final\s+answer\s*[:\-]\s*", re.IGNORECASE)

_PREFIX_PATTERNS = (
    re.compile(
        r"^(?:therefore|thus|hence|so),?\s+(?:the\s+)?(?:final\s+)?answer\s*(?:is\s*:?|[:\-])\s*",
        re.IGNORECASE,
    ),
    re.compile(r"^(?:the\s+)?(?:final\s+)?answer\s*(?:is\s*:?|[:\-])\s*", re.IGNORECASE),
    re.compile(r"^(?:the\s+)?result\s*(?:is\s*:?|[:\-])\s*", re.IGNORECASE),
    re.compile(r"^(?:output|solution)\s*:\s*", re.IGNORECASE),
)

_NUMBER_RE = re.compile(
    r"^(?P<currency>USD|EUR|GBP|CAD|AUD|JPY|CHF|[$€£¥])?\s*"
    r"(?P<sign>[+-])?\s*"
    r"(?P<currency_after>[$€£¥])?\s*"
    r"(?P<digits>(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*"
    r"(?P<percent>%)?$"
)

_QUOTE_PAIRS = (
    ('"', '"'),
    ("'", "'"),
    ("\u201c", "\u201d"),
    ("\u2018", "\u2019"),
)

_MARKDOWN_PAIRS = (
    ("**", "**"),
    ("__", "__"),
    ("```", "```"),
    ("`", "`"),
    ("*", "*"),
)


def _extract_after_final_marker(text: str) -> str:
    """Return text after the last FINAL ANSWER marker if present."""
    matches = list(_FINAL_ANSWER_RE.finditer(text))
    if matches:
        tail = text[matches[-1].end() :].strip()
        lines = [line.strip() for line in tail.splitlines() if line.strip()]
        return lines[0] if lines else ""

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return ""
    if len(lines) == 1:
        return lines[0]
    # When reasoning precedes a final line without an explicit marker, take the last line.
    return lines[-1]


def _strip_wrappers(text: str) -> str:
    """Strip surrounding markdown markers, quotes, and conversational prefixes."""
    cleaned = text.strip()
    changed = True
    while changed and cleaned:
        changed = False
        for left, right in _MARKDOWN_PAIRS:
            min_len = len(left) + len(right)
            if cleaned.startswith(left) and cleaned.endswith(right) and len(cleaned) > min_len:
                cleaned = cleaned[len(left) : -len(right)].strip()
                changed = True
        for left, right in _QUOTE_PAIRS:
            if cleaned.startswith(left) and cleaned.endswith(right) and len(cleaned) > 2:
                cleaned = cleaned[1:-1].strip()
                changed = True
        for pattern in _PREFIX_PATTERNS:
            updated = pattern.sub("", cleaned, count=1).strip()
            if updated != cleaned:
                cleaned = updated
                changed = True
        # Remove inline bold or backticks remaining inside short answers.
        if "**" in cleaned:
            cleaned = cleaned.replace("**", "").strip()
            changed = True
        if "`" in cleaned:
            cleaned = cleaned.replace("`", "").strip()
            changed = True
    return cleaned


def _strip_trailing_punctuation(text: str) -> str:
    """Remove trailing sentence punctuation while leaving decimals intact."""
    cleaned = text.rstrip()
    while cleaned and cleaned[-1] in ".!?;":
        cleaned = cleaned[:-1].rstrip()
    return cleaned


def _format_decimal_str(raw_number: str, sign: str = "") -> str:
    """Convert a cleaned numeric string to canonical decimal representation."""
    try:
        value = Decimal(f"{sign}{raw_number}")
    except InvalidOperation:
        return f"{sign}{raw_number}"

    if value == 0:
        return "0"

    normalized = value.normalize()
    text = format(normalized, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in {"-0", "+0", ""} else text


def _normalize_atom(text: str) -> str:
    """Normalize a single answer token (either numeric or short string)."""
    cleaned = _strip_trailing_punctuation(_strip_wrappers(text))
    cleaned = _strip_wrappers(cleaned)
    cleaned = _strip_trailing_punctuation(cleaned)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return ""

    num_match = _NUMBER_RE.match(cleaned)
    if num_match:
        sign = "-" if num_match.group("sign") == "-" else ""
        digits = num_match.group("digits").replace(",", "")
        return _format_decimal_str(digits, sign=sign)

    return cleaned


def normalize_gaia_answer(raw_answer: str | int | float | bool | None) -> str:
    """Normalize an agent output into GAIA Unit 4 exact-match format.

    Rules applied:
    1. Extract content after the last ``FINAL ANSWER:`` marker when present.
    2. Strip conversational prefixes, markdown wrappers, quotes, and trailing periods.
    3. Canonicalize single numbers with currency symbols, percent signs, or thousands
       commas (for example, ``$1,250.00`` becomes ``1250``).
    4. Preserve comma-separated lists with consistent ``", "`` spacing and clean items.
    """
    if raw_answer is None:
        return ""
    if isinstance(raw_answer, bool):
        return "True" if raw_answer else "False"
    if isinstance(raw_answer, int):
        return str(raw_answer)
    if isinstance(raw_answer, float):
        return _format_decimal_str(str(raw_answer))

    extracted = _extract_after_final_marker(str(raw_answer))
    cleaned = _strip_trailing_punctuation(_strip_wrappers(extracted))
    cleaned = _strip_wrappers(cleaned)
    cleaned = _strip_trailing_punctuation(cleaned)
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return ""

    # Single thousands-grouped number (no spaces around commas) stays a single number.
    num_match = _NUMBER_RE.match(cleaned)
    if num_match:
        sign = "-" if num_match.group("sign") == "-" else ""
        digits = num_match.group("digits").replace(",", "")
        return _format_decimal_str(digits, sign=sign)

    # Comma-separated list handling.
    if "," in cleaned:
        parts = [_normalize_atom(part) for part in cleaned.split(",")]
        non_empty = [part for part in parts if part]
        return ", ".join(non_empty)

    return cleaned
