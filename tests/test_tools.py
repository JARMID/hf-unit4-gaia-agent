"""Unit tests for safe local tools: calculator, files, search, and reversed text."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import requests

from gaia_agent.tools import (
    fetch_task_file,
    inspect_file,
    reverse_text_decoder,
    safe_calculator,
    web_search_wikipedia,
)


class _MockResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        content: bytes = b"",
        json_data: Any = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self.content = content
        self._json_data = json_data
        self.headers = headers or {}

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._json_data


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        ("2 + 3 * 4", "14"),
        ("(15 * (4 + 8)) - sqrt(144)", "168"),
        ("0.1 + 0.2", "0.3"),
        ("2 ** 10", "1024"),
        ("pow(2, 8)", "256"),
        ("round(pi, 4)", "3.1416"),
        ("abs(-19) + floor(3.9) + ceil(2.1)", "25"),
        ("sin(0) + cos(0)", "1"),
        ("log10(1000)", "3"),
        ("factorial(5)", "120"),
        ("sum([10, 20, 30])", "60"),
        ("mean([10, 20, 30])", "20"),
        ("median([10, 50, 20])", "20"),
        ("min(4, 2, 9) + max([4, 2, 9])", "11"),
        ("-5 + +12", "7"),
        ("17 // 5 + 17 % 5", "5"),
    ],
)
def test_safe_calculator_valid_expressions(expr: str, expected: str) -> None:
    assert safe_calculator(expr) == expected


@pytest.mark.parametrize(
    "unsafe_expr",
    [
        "__import__('os').system('echo blocked')",
        "open('/etc/passwd').read()",
        "(lambda x: x + 1)(5)",
        "[x for x in range(5)]",
        "__builtins__",
        "1 .__class__",
        "2 ** 5000",
        "10000000 ** 20",
        "factorial(500)",
        "factorial(-1)",
        "round(3.14, ndigits=1)",
        "'hello'",
        "True + 1",
        "unknown_func(1)",
        "",
        "1 + " + "1 + " * 200 + "1",
        "sum()",
        "sum([])",
        "sqrt(1, 2)",
        "pow(2)",
        "round(1, 2, 3)",
        "[1, 2, 3]",
    ],
)
def test_safe_calculator_rejects_injections_and_invalid_inputs(unsafe_expr: str) -> None:
    with pytest.raises(ValueError):
        safe_calculator(unsafe_expr)


def test_inspect_file_csv_json_python_and_text(tmp_path: Path) -> None:
    csv_file = tmp_path / "sales.csv"
    csv_file.write_text(
        "product,category,revenue\n"
        "Laptop,Electronics,1200\n"
        "Mouse,Electronics,50\n"
        "Desk,Furniture,400\n",
        encoding="utf-8",
    )
    csv_info = inspect_file(csv_file, base_dir=tmp_path)
    assert csv_info["file_type"] == "csv"
    assert csv_info["row_count"] == 3
    assert csv_info["numeric_summary"]["revenue"]["sum"] == 1650.0

    json_file = tmp_path / "records.json"
    json_file.write_text(
        json.dumps([{"name": "Alpha", "score": 88}, {"name": "Beta", "score": 95}]),
        encoding="utf-8",
    )
    json_info = inspect_file(json_file, base_dir=tmp_path)
    assert json_info["file_type"] == "json"
    assert json_info["summary"]["numeric_summary"]["score"]["max"] == 95.0

    obj_json = tmp_path / "meta.json"
    obj_json.write_text(json.dumps({"owner": "Ada", "count": 4}), encoding="utf-8")
    obj_info = inspect_file(obj_json, base_dir=tmp_path)
    assert obj_info["summary"]["keys"] == ["owner", "count"]

    # Python file must be parsed statically and never executed.
    sentinel = tmp_path / "should_not_exist.txt"
    py_file = tmp_path / "snippet.py"
    py_file.write_text(
        f"from pathlib import Path\n"
        f"Path({str(sentinel)!r}).write_text('executed')\n"
        "class Helper:\n    pass\n"
        "def compute_total(x):\n    return x * 2\n",
        encoding="utf-8",
    )
    py_info = inspect_file(py_file, base_dir=tmp_path)
    assert py_info["file_type"] == "python"
    assert py_info["functions"] == ["compute_total"]
    assert py_info["classes"] == ["Helper"]
    assert not sentinel.exists()

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("Code: GAIA-42\nStatus: Ready\n", encoding="utf-8")
    txt_info = inspect_file(txt_file, base_dir=tmp_path)
    assert txt_info["file_type"] == "text"
    assert txt_info["line_count"] == 2


def test_inspect_file_enforces_confinement_and_size_limits(tmp_path: Path) -> None:
    allowed = tmp_path / "allowed"
    allowed.mkdir()
    outside = tmp_path / "outside.txt"
    outside.write_text("secret", encoding="utf-8")

    with pytest.raises(PermissionError):
        inspect_file(outside, base_dir=allowed)

    big_file = allowed / "big.txt"
    big_file.write_text("x" * 2048, encoding="utf-8")
    with pytest.raises(ValueError):
        inspect_file(big_file, base_dir=allowed, max_bytes=128)

    with pytest.raises(FileNotFoundError):
        inspect_file(allowed / "missing.txt", base_dir=allowed)


def test_fetch_task_file_downloads_and_sanitizes(tmp_path: Path) -> None:
    requested_urls: list[str] = []

    def fake_get(url: str, **kwargs: Any) -> _MockResponse:
        requested_urls.append(url)
        return _MockResponse(
            content=b"item,amount\nA,10\nB,25\n",
            headers={"Content-Disposition": 'attachment; filename="../../report.csv"'},
        )

    downloaded = fetch_task_file(
        task_id="task-001",
        target_dir=tmp_path,
        http_get=fake_get,
    )
    assert requested_urls == ["https://agents-course-unit4-scoring.hf.space/files/task-001"]
    assert downloaded.parent == tmp_path.resolve()
    assert downloaded.name == "report.csv"
    assert "A,10" in downloaded.read_text(encoding="utf-8")

    with pytest.raises(ValueError):
        fetch_task_file(task_id="../escape", target_dir=tmp_path, http_get=fake_get)

    with pytest.raises(ValueError):
        fetch_task_file(task_id="task-002", target_dir=tmp_path, http_get=fake_get, max_bytes=5)


def test_web_search_wikipedia_and_duckduckgo_fallback() -> None:
    def mock_wiki_get(url: str, **kwargs: Any) -> _MockResponse:
        if "wikipedia.org" in url:
            return _MockResponse(
                json_data={
                    "query": {
                        "search": [
                            {
                                "title": "Ada Lovelace",
                                "snippet": (
                                    "Born in <span class='searchmatch'>1815</span> in London."
                                ),
                            }
                        ]
                    }
                }
            )
        raise AssertionError("DuckDuckGo should not be called when Wikipedia succeeds")

    wiki_hits = web_search_wikipedia("Ada Lovelace", http_get=mock_wiki_get)
    assert len(wiki_hits) == 1
    assert wiki_hits[0]["source"] == "wikipedia"
    assert wiki_hits[0]["snippet"] == "Born in 1815 in London."
    assert wiki_hits[0]["url"].endswith("/Ada_Lovelace")

    def mock_fallback_get(url: str, **kwargs: Any) -> _MockResponse:
        if "wikipedia.org" in url:
            raise requests.ConnectionError("wiki offline")
        return _MockResponse(
            json_data={
                "Heading": "Python",
                "AbstractText": "Python was created by Guido van Rossum.",
                "AbstractURL": "https://example.org/python",
                "RelatedTopics": [
                    {"Text": "Python 3.14 release notes", "FirstURL": "https://example.org/314"}
                ],
            }
        )

    ddg_hits = web_search_wikipedia("Python creator", http_get=mock_fallback_get)
    assert len(ddg_hits) == 2
    assert ddg_hits[0]["source"] == "duckduckgo"
    assert "Guido van Rossum" in ddg_hits[0]["snippet"]

    def mock_all_fail(url: str, **kwargs: Any) -> _MockResponse:
        raise requests.Timeout("timed out")

    assert web_search_wikipedia("anything", http_get=mock_all_fail) == []
    with pytest.raises(ValueError):
        web_search_wikipedia("   ", http_get=mock_wiki_get)


def test_reverse_text_decoder_full_word_and_normal() -> None:
    gaia_prompt = (
        '.rewsna eht sa "tfel" drow eht fo etisoppo eht etirw '
        ",ecnetnes siht dnatsrednu uoy fI"
    )
    decoded = reverse_text_decoder(gaia_prompt)
    assert decoded["detected"] is True
    assert decoded["mode"] == "full"
    assert decoded["decoded"] == (
        'If you understand this sentence, write the opposite of the word "left" as the answer.'
    )

    word_reversed = reverse_text_decoder("etirw eht rewsna ylno")
    assert word_reversed["detected"] is True
    assert word_reversed["mode"] == "word"
    assert word_reversed["decoded"] == "write the answer only"

    normal = reverse_text_decoder("What is the capital of France?")
    assert normal["detected"] is False
    assert normal["mode"] == "none"

    empty = reverse_text_decoder("   ")
    assert empty["detected"] is False
    assert empty["decoded"] == ""
