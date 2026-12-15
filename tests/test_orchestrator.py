"""Unit and integration tests for LLM adapters and GaiaAgent orchestration."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from agent import BasicAgent, GaiaAgent
from gaia_agent.llm import (
    AnthropicLLMClient,
    GeminiLLMClient,
    HuggingFaceLLMClient,
    build_llm_client,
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
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> Any:
        return self._json_data


class _ScriptedLLM:
    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls: list[tuple[str, str]] = []

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        if not self._replies:
            return "FINAL ANSWER: done"
        return self._replies.pop(0)


def test_basic_agent_alias() -> None:
    assert BasicAgent is GaiaAgent


def test_offline_math_and_injection_rejection(tmp_path: Path) -> None:
    agent = GaiaAgent(provider="offline", work_dir=tmp_path)

    trace = agent.solve_with_trace("What is 15 * (4 + 8) - sqrt(144)?")
    assert trace["answer"] == "168"
    assert trace["backend"] == "langgraph"
    assert trace["steps"] == 1
    assert trace["tool_history"][0]["tool"] == "safe_calculator"

    assert agent("Calculate mean([10, 20, 30, 40])") == "25"

    bad_trace = agent.solve_with_trace("Calculate __import__('os').system('echo pwned')")
    assert bad_trace["answer"] == ""
    assert bad_trace["error"] is not None
    assert bad_trace["tool_history"][0]["ok"] is False


def test_offline_reversed_text_and_string_puzzles(tmp_path: Path) -> None:
    agent = GaiaAgent(provider="offline", work_dir=tmp_path)

    gaia_prompt = (
        '.rewsna eht sa "tfel" drow eht fo etisoppo eht etirw '
        ",ecnetnes siht dnatsrednu uoy fI"
    )
    trace = agent.solve_with_trace(gaia_prompt)
    assert trace["answer"] == "right"
    assert trace["tool_history"][0]["tool"] == "reverse_text_decoder"

    assert agent('Reverse the string "desserts"') == "stressed"
    assert agent('.rewsna eht sa "nora" drow eht etirw ,siht daer uoy fI') == "aron"


def test_offline_csv_and_json_attachment_analysis(tmp_path: Path) -> None:
    csv_bytes = (
        b"product,category,revenue\n"
        b"Laptop,Electronics,1200\n"
        b"Monitor,Electronics,350\n"
        b"Chair,Furniture,180\n"
        b"Desk,Furniture,420\n"
    )

    json_bytes = json.dumps(
        {
            "store": "North Hub",
            "orders": [
                {"item": "Keyboard", "category": "Tech", "amount": 90},
                {"item": "Headset", "category": "Tech", "amount": 160},
                {"item": "Lamp", "category": "Home", "amount": 40},
            ],
        }
    ).encode("utf-8")

    def fake_get(url: str, **kwargs: Any) -> _MockResponse:
        if url.endswith("/files/csv-task"):
            return _MockResponse(content=csv_bytes)
        if url.endswith("/files/json-task"):
            return _MockResponse(content=json_bytes)
        raise AssertionError(f"Unexpected URL: {url}")

    agent = GaiaAgent(provider="offline", work_dir=tmp_path, http_get=fake_get)

    sum_trace = agent.solve_with_trace(
        "What is the total revenue for Electronics items?",
        task_id="csv-task",
        file_name="sales.csv",
    )
    assert sum_trace["answer"] == "1550"
    tools_used = [entry["tool"] for entry in sum_trace["tool_history"]]
    assert tools_used == ["fetch_task_file", "inspect_file", "safe_calculator"]

    max_entity = agent(
        "Which product has the highest revenue?",
        task_id="csv-task",
        file_name="sales.csv",
    )
    assert max_entity == "Laptop"

    min_entity = agent(
        "Which product has the lowest revenue?",
        task_id="csv-task",
        file_name="sales.csv",
    )
    assert min_entity == "Chair"

    avg_furniture = agent(
        "What is the average revenue for Furniture?",
        task_id="csv-task",
        file_name="sales.csv",
    )
    assert avg_furniture == "300"

    count_electronics = agent(
        "How many Electronics rows are in this file?",
        task_id="csv-task",
        file_name="sales.csv",
    )
    assert count_electronics == "2"

    json_total = agent(
        "What is the combined amount for Tech orders?",
        task_id="json-task",
        file_name="orders.json",
    )
    assert json_total == "250"

    json_max = agent(
        "What is the maximum amount across all orders?",
        task_id="json-task",
        file_name="orders.json",
    )
    assert json_max == "160"

    median_rev = agent(
        "What is the median revenue?",
        task_id="csv-task",
        file_name="sales.csv",
    )
    assert median_rev == "385"

    flat_json = tmp_path / "config.json"
    flat_json.write_text(json.dumps({"release_year": 2026, "region": "Europe"}), encoding="utf-8")
    assert agent("What is the release year?", local_file_path=flat_json) == "2026"


def test_offline_python_and_text_attachments(tmp_path: Path) -> None:
    py_file = tmp_path / "calc.py"
    py_source = "def alpha():\n    return 1\n\ndef beta():\n    return 2\n"
    py_file.write_text(py_source, encoding="utf-8")

    txt_file = tmp_path / "summary.txt"
    txt_file.write_text("Project Code: ORION-7\nOwner: Ada\n", encoding="utf-8")

    agent = GaiaAgent(provider="offline", work_dir=tmp_path)
    assert agent("How many functions are defined in this file?", local_file_path=py_file) == "2"
    assert agent("List the function names in this file.", local_file_path=py_file) == "alpha, beta"
    assert agent("What is the Project Code?", local_file_path=txt_file) == "ORION-7"
    assert agent("How many lines are in the file?", local_file_path=txt_file) == "2"


def test_offline_multihop_wikipedia_reasoning(tmp_path: Path) -> None:
    def mock_wiki(url: str, params: dict[str, Any] | None = None, **kwargs: Any) -> _MockResponse:
        query = (params or {}).get("srsearch", "").lower()
        if "marie curie" in query:
            return _MockResponse(
                json_data={
                    "query": {
                        "search": [
                            {
                                "title": "Marie Curie",
                                "snippet": "Marie Curie was born in Warsaw, Poland in 1867.",
                            }
                        ]
                    }
                }
            )
        if "poland" in query:
            return _MockResponse(
                json_data={
                    "query": {
                        "search": [
                            {
                                "title": "Poland",
                                "snippet": (
                                    "Poland is a country in Central Europe. "
                                    "Its capital is Warsaw."
                                ),
                            }
                        ]
                    }
                }
            )
        if "ada lovelace" in query:
            return _MockResponse(
                json_data={
                    "query": {
                        "search": [
                            {
                                "title": "Ada Lovelace",
                                "snippet": "Augusta Ada King was born in 1815 in London.",
                            }
                        ]
                    }
                }
            )
        if "world wide web" in query:
            return _MockResponse(
                json_data={
                    "query": {
                        "search": [
                            {
                                "title": "World Wide Web",
                                "snippet": "The World Wide Web was invented by Tim Berners-Lee.",
                            }
                        ]
                    }
                }
            )
        if "warsaw" in query:
            return _MockResponse(
                json_data={
                    "query": {
                        "search": [
                            {
                                "title": "Warsaw",
                                "snippet": "Warsaw has a population of 1,860,281.",
                            }
                        ]
                    }
                }
            )
        return _MockResponse(json_data={"query": {"search": []}})

    agent = GaiaAgent(provider="offline", work_dir=tmp_path, http_get=mock_wiki)

    multihop_trace = agent.solve_with_trace(
        "What is the capital of the country where Marie Curie was born?"
    )
    assert multihop_trace["answer"] == "Warsaw"
    assert multihop_trace["steps"] == 2
    assert [e["tool"] for e in multihop_trace["tool_history"]] == [
        "web_search_wikipedia",
        "web_search_wikipedia",
    ]

    year_answer = agent("In what year was Ada Lovelace born?")
    assert year_answer == "1815"

    inventor_answer = agent("Who invented the World Wide Web?")
    assert inventor_answer == "Tim Berners-Lee"

    pop_answer = agent("What is the population of the capital of Poland?")
    assert pop_answer == "1860281"


def test_langgraph_react_with_scripted_llm_and_max_steps(tmp_path: Path) -> None:
    llm = _ScriptedLLM(
        [
            "ACTION: safe_calculator | INPUT: 6 * 7",
            "FINAL ANSWER: $42.00.",
        ]
    )
    agent = GaiaAgent(llm_client=llm, work_dir=tmp_path, max_steps=4)
    trace = agent.solve_with_trace("Compute six times seven.")
    assert trace["answer"] == "42"
    assert trace["steps"] == 1
    assert len(llm.calls) == 2

    # JSON action directive and unknown tool resilience.
    json_llm = _ScriptedLLM(
        [
            json.dumps({"action": "unknown_tool", "input": "x"}),
            json.dumps({"final_answer": "The answer is Paris."}),
        ]
    )
    agent2 = GaiaAgent(llm_client=json_llm, work_dir=tmp_path, max_steps=3)
    trace2 = agent2.solve_with_trace("Name a city.")
    assert trace2["answer"] == "Paris"
    assert trace2["tool_history"][0]["ok"] is False

    # Enforce max_steps cap when an LLM keeps requesting actions.
    looping_llm = _ScriptedLLM(
        [
            "ACTION: safe_calculator | INPUT: 1 + 1",
            "ACTION: safe_calculator | INPUT: 2 + 2",
            "ACTION: safe_calculator | INPUT: 3 + 3",
        ]
    )
    capped = GaiaAgent(llm_client=looping_llm, work_dir=tmp_path, max_steps=2)
    capped_trace = capped.solve_with_trace("Loop forever")
    assert capped_trace["steps"] == 2


def test_smolagents_backend_mock_and_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    # Without smolagents installed, fallback to LangGraph works cleanly.
    fallback_agent = GaiaAgent(backend="smolagents", provider="offline", work_dir=tmp_path)
    assert fallback_agent("What is 9 * 9?") == "81"

    strict_agent = GaiaAgent(
        backend="smolagents",
        provider="offline",
        strict_backend=True,
        work_dir=tmp_path,
    )
    strict_trace = strict_agent.solve_with_trace("What is 9 * 9?")
    assert strict_trace["answer"] == ""
    assert "smolagents is not installed" in (strict_trace["error"] or "")

    # Inject a lightweight mock smolagents module to test the full adapter path.
    fake_smol = types.ModuleType("smolagents")

    class _FakeToolCallingAgent:
        def __init__(self, tools: list[Any], model: Any, max_steps: int) -> None:
            self.tools = tools
            self.model = model
            self.max_steps = max_steps

        def run(self, prompt: str) -> str:
            calc = self.tools[0]
            return f"FINAL ANSWER: {calc('21 * 2')}."

    fake_smol.tool = lambda fn: fn  # type: ignore[attr-defined]
    fake_smol.ToolCallingAgent = _FakeToolCallingAgent  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "smolagents", fake_smol)

    smol_agent = GaiaAgent(
        backend="smolagents",
        provider="offline",
        smolagents_model=object(),
        work_dir=tmp_path,
    )
    smol_trace = smol_agent.solve_with_trace("Double 21")
    assert smol_trace["backend"] == "smolagents"
    assert smol_trace["answer"] == "42"

    with pytest.raises(ValueError):
        GaiaAgent(backend="unsupported_engine")


def test_llm_clients_and_provider_builder(monkeypatch: pytest.MonkeyPatch) -> None:
    class _FakeChoice:
        message = types.SimpleNamespace(content="FINAL ANSWER: 7")

    fake_hf = types.SimpleNamespace(
        chat_completion=lambda **kwargs: types.SimpleNamespace(choices=[_FakeChoice()])
    )
    assert HuggingFaceLLMClient(client=fake_hf).complete("sys", "usr") == "FINAL ANSWER: 7"

    fake_anthropic = types.SimpleNamespace(
        messages=types.SimpleNamespace(
            create=lambda **kwargs: types.SimpleNamespace(
                content=[types.SimpleNamespace(text="FINAL ANSWER: 8")]
            )
        )
    )
    assert AnthropicLLMClient(client=fake_anthropic).complete("sys", "usr") == "FINAL ANSWER: 8"

    fake_gemini = types.SimpleNamespace(
        models=types.SimpleNamespace(
            generate_content=lambda **kwargs: types.SimpleNamespace(text="FINAL ANSWER: 9")
        )
    )
    assert GeminiLLMClient(client=fake_gemini).complete("sys", "usr") == "FINAL ANSWER: 9"

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert build_llm_client("auto") is None
    assert build_llm_client("offline") is None

    with pytest.raises(ValueError):
        build_llm_client("huggingface")
    with pytest.raises(ValueError):
        build_llm_client("anthropic")
    with pytest.raises(ValueError):
        build_llm_client("gemini")

    monkeypatch.setenv("HF_TOKEN", "your_huggingface_token_here")
    assert build_llm_client("auto") is None

    monkeypatch.setenv("HF_TOKEN", "hf_test_synthetic_token")
    assert isinstance(build_llm_client("auto"), HuggingFaceLLMClient)
    assert isinstance(build_llm_client("huggingface"), HuggingFaceLLMClient)

    monkeypatch.delenv("HF_TOKEN")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-synthetic")
    assert isinstance(build_llm_client("auto"), AnthropicLLMClient)
    assert isinstance(build_llm_client("anthropic"), AnthropicLLMClient)

    monkeypatch.delenv("ANTHROPIC_API_KEY")
    monkeypatch.setenv("GEMINI_API_KEY", "gem-synthetic")
    assert isinstance(build_llm_client("auto"), GeminiLLMClient)
    assert isinstance(build_llm_client("gemini"), GeminiLLMClient)

    with pytest.raises(ValueError):
        build_llm_client("unknown")
