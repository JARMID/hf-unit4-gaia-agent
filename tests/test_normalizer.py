"""Unit tests for strict GAIA Unit 4 exact-match answer normalization."""

from __future__ import annotations

import pytest

from gaia_agent.normalizer import normalize_gaia_answer


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("FINAL ANSWER: 42.", "42"),
        ("Let me calculate step by step.\nFINAL ANSWER: **Paris**.", "Paris"),
        ("FINAL ANSWER: wrong\nActually rechecking...\nFINAL ANSWER: 1969!", "1969"),
        ("The answer is Paris.", "Paris"),
        ("The final answer is: 'Ada Lovelace'.", "Ada Lovelace"),
        ("Therefore, the answer is `right`.", "right"),
        ("Result: 1,250", "1250"),
        ("Output: $1,250.00", "1250"),
        ("USD 1,250.50", "1250.5"),
        ("-1,000.00", "-1000"),
        ("25%", "25"),
        ("0.00", "0"),
        ("-0.0", "0"),
        ("1, 2, 3", "1, 2, 3"),
        ("apple,banana ,  'cherry'.", "apple, banana, cherry"),
        ("$10, $20, $30", "10, 20, 30"),
        ("Paris, France.", "Paris, France"),
        ("  **Yes**  ", "Yes"),
        ("Reasoning line 1\nThe answer is 7.", "7"),
        ("FINAL ANSWER:\n   Tokyo  ", "Tokyo"),
        ("", ""),
        ("   ", ""),
    ],
)
def test_normalize_gaia_answer_strings(raw: str, expected: str) -> None:
    assert normalize_gaia_answer(raw) == expected


def test_normalize_gaia_answer_non_string_types() -> None:
    assert normalize_gaia_answer(None) == ""
    assert normalize_gaia_answer(True) == "True"
    assert normalize_gaia_answer(False) == "False"
    assert normalize_gaia_answer(42) == "42"
    assert normalize_gaia_answer(42.0) == "42"
    assert normalize_gaia_answer(3.1400) == "3.14"
