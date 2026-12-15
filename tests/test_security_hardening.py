"""Security regression tests for file confinement and calculator DoS guards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from gaia_agent.orchestrator import GaiaAgent
from gaia_agent.tools import safe_calculator


def test_langgraph_tool_node_blocks_arbitrary_external_file_read(tmp_path: Path) -> None:
    """B1 regression: LLM tool_input pointing outside work_dir must fail closed."""
    work_dir = tmp_path / "sandbox"
    work_dir.mkdir()
    secret_file = tmp_path / "host_secret.txt"
    secret_file.write_text("SECRET_TOKEN=do_not_expose", encoding="utf-8")

    agent = GaiaAgent(work_dir=work_dir)
    state: dict[str, Any] = {
        "question": "Read host secret",
        "local_file_path": None,
        "tool_history": [],
        "pending_tool": {"name": "inspect_file", "input": str(secret_file)},
        "raw_answer": "",
        "final_answer": "",
        "steps": 0,
        "max_steps": 3,
    }
    updated = agent._tool_node(state)
    entry = updated["tool_history"][-1]
    assert entry["ok"] is False
    assert "outside the allowed workspace" in entry["error"]


def test_confined_file_allows_explicit_trusted_attachment_only(tmp_path: Path) -> None:
    """Trusted caller-supplied attachment works while sibling files remain blocked."""
    work_dir = tmp_path / "sandbox"
    work_dir.mkdir()
    ext_dir = tmp_path / "external"
    ext_dir.mkdir()
    allowed_file = ext_dir / "task_data.txt"
    allowed_file.write_text("value=42", encoding="utf-8")
    sibling_secret = ext_dir / "other_secret.txt"
    sibling_secret.write_text("forbidden", encoding="utf-8")

    agent = GaiaAgent(work_dir=work_dir)
    ok_result = agent._inspect_confined_file(
        str(allowed_file),
        allowed_external_file=str(allowed_file),
    )
    assert ok_result["file_type"] == "text"

    with pytest.raises(ValueError, match="outside the allowed workspace"):
        agent._inspect_confined_file(
            str(sibling_secret),
            allowed_external_file=str(allowed_file),
        )


def test_smolagents_file_tool_blocks_arbitrary_external_file_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """B2 regression: smolagents file_tool must reject paths outside work_dir."""
    work_dir = tmp_path / "sandbox"
    work_dir.mkdir()
    secret_file = tmp_path / "outside.env"
    secret_file.write_text("TOKEN=secret", encoding="utf-8")

    captured_tools: dict[str, Any] = {}

    class FakeToolCallingAgent:
        def __init__(self, tools: list[Any], model: Any, max_steps: int) -> None:
            for fn in tools:
                captured_tools[fn.__name__] = fn

        def run(self, prompt: str) -> str:
            return "FINAL ANSWER: ok"

    class FakeSmolModule:
        ToolCallingAgent = FakeToolCallingAgent

        @staticmethod
        def tool(fn: Any) -> Any:
            return fn

    monkeypatch.setattr(
        "gaia_agent.orchestrator.importlib.import_module",
        lambda name: FakeSmolModule,
    )
    agent = GaiaAgent(work_dir=work_dir, backend="smolagents", smolagents_model=object())
    agent._run_smolagents("Check file")

    with pytest.raises(ValueError, match="outside the allowed workspace"):
        captured_tools["file_tool"](str(secret_file))


def test_safe_calculator_blocks_chained_exponentiation_dos() -> None:
    """M1 regression: chained powers must be blocked before huge integer allocation."""
    with pytest.raises(ValueError, match="safe calculation limit"):
        safe_calculator("(((((((9**1000)**12)**12)**12)**12)**12)**12)")
    with pytest.raises(ValueError, match="safe calculation limit"):
        safe_calculator("((9**100)**12)")
    assert safe_calculator("2**10") == "1024"
