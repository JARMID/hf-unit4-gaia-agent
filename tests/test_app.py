"""End-to-end mock tests for the Hugging Face Space Gradio app and /submit contract."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import requests

import app
from agent import GaiaAgent


class _MockResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        content: bytes = b"",
        json_data: Any = None,
        text: str = "",
    ) -> None:
        self.status_code = status_code
        self.content = content
        self._json_data = json_data
        self.text = text

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            error = requests.HTTPError(f"HTTP {self.status_code}")
            error.response = self  # type: ignore[assignment]
            raise error

    def json(self) -> Any:
        return self._json_data


def test_run_and_submit_all_not_logged_in(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("HTTP must not be called when user is not logged in")

    monkeypatch.setattr(requests, "get", fail_if_called)
    monkeypatch.setattr(requests, "post", fail_if_called)

    status, df = app.run_and_submit_all(None)
    assert "log in" in status.lower()
    assert df is None

    blank_profile = app.OAuthProfile(username="   ")
    status2, df2 = app.run_and_submit_all(blank_profile)
    assert "log in" in status2.lower()
    assert df2 is None


def test_run_and_submit_all_end_to_end_contract(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("SPACE_ID", "GARLID/hf-unit4-gaia-agent")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    mock_questions = [
        {
            "task_id": "q-math-1",
            "question": "What is 15 * (4 + 8) - sqrt(144)?",
        },
        {
            "task_id": "q-rev-2",
            "question": (
                '.rewsna eht sa "tfel" drow eht fo etisoppo eht etirw '
                ",ecnetnes siht dnatsrednu uoy fI"
            ),
        },
        {
            "task_id": "q-csv-3",
            "question": "What is the total revenue for Electronics items?",
            "file_name": "sales.csv",
        },
    ]
    csv_payload = (
        b"product,category,revenue\n"
        b"Laptop,Electronics,1200\n"
        b"Mouse,Electronics,50\n"
        b"Chair,Furniture,300\n"
    )
    captured_post: dict[str, Any] = {}

    def fake_get(url: str, **kwargs: Any) -> _MockResponse:
        if url == f"{app.DEFAULT_API_URL}/questions":
            return _MockResponse(json_data=mock_questions)
        if url == f"{app.DEFAULT_API_URL}/files/q-csv-3":
            return _MockResponse(content=csv_payload)
        raise AssertionError(f"Unexpected GET URL: {url}")

    def fake_post(url: str, json: dict[str, Any] | None = None, **kwargs: Any) -> _MockResponse:
        captured_post["url"] = url
        captured_post["json"] = json
        captured_post["timeout"] = kwargs.get("timeout")
        return _MockResponse(
            json_data={
                "username": "GARLID",
                "score": 100,
                "correct_count": 3,
                "total_attempted": 3,
                "message": "All 3 benchmark answers matched.",
            }
        )

    monkeypatch.setattr(requests, "get", fake_get)
    monkeypatch.setattr(requests, "post", fake_post)

    profile = app.OAuthProfile(username="  GARLID  ")
    status, df = app.run_and_submit_all(profile)

    assert "Submission Successful!" in status
    assert "Overall Score: 100% (3/3 correct)" in status
    assert isinstance(df, pd.DataFrame)
    assert list(df["Task ID"]) == ["q-math-1", "q-rev-2", "q-csv-3"]
    assert list(df["Submitted Answer"]) == ["168", "right", "1250"]

    assert captured_post["url"] == f"{app.DEFAULT_API_URL}/submit"
    assert captured_post["timeout"] == 60
    assert captured_post["json"] == {
        "username": "GARLID",
        "agent_code": "https://huggingface.co/spaces/GARLID/hf-unit4-gaia-agent/tree/main",
        "answers": [
            {"task_id": "q-math-1", "submitted_answer": "168"},
            {"task_id": "q-rev-2", "submitted_answer": "right"},
            {"task_id": "q-csv-3", "submitted_answer": "1250"},
        ],
    }


def test_execute_evaluation_error_paths(tmp_path: Path) -> None:
    profile = app.OAuthProfile(username="GARLID")
    offline_agent = GaiaAgent(provider="offline", work_dir=tmp_path)

    def fail_questions(url: str, **kwargs: Any) -> _MockResponse:
        raise requests.ConnectionError("server unreachable")

    status, df = app.execute_evaluation_and_submit(
        profile,
        agent=offline_agent,
        http_get=fail_questions,
    )
    assert "Error fetching questions" in status
    assert df is None

    def empty_questions(url: str, **kwargs: Any) -> _MockResponse:
        return _MockResponse(json_data=[])

    status_empty, df_empty = app.execute_evaluation_and_submit(
        profile,
        agent=offline_agent,
        http_get=empty_questions,
    )
    assert "empty or invalid" in status_empty.lower()
    assert df_empty is None

    def ok_questions(url: str, **kwargs: Any) -> _MockResponse:
        return _MockResponse(json_data=[{"task_id": "t1", "question": "What is 2 + 2?"}])

    def fail_submit(url: str, **kwargs: Any) -> _MockResponse:
        return _MockResponse(status_code=500, text="Internal scoring error")

    status_http, df_http = app.execute_evaluation_and_submit(
        profile,
        agent=offline_agent,
        http_get=ok_questions,
        http_post=fail_submit,
    )
    assert "HTTP error" in status_http
    assert isinstance(df_http, pd.DataFrame)
    assert len(df_http) == 1

    class _ExplodingAgent:
        def __call__(self, question: str, **kwargs: Any) -> str:
            raise RuntimeError("boom")

    def ok_submit(url: str, json: dict[str, Any] | None = None, **kwargs: Any) -> _MockResponse:
        return _MockResponse(json_data={"username": "GARLID", "score": 0, "correct_count": 0})

    status_err, df_err = app.execute_evaluation_and_submit(
        profile,
        agent=_ExplodingAgent(),
        http_get=ok_questions,
        http_post=ok_submit,
    )
    assert "Submission Successful!" in status_err
    assert df_err is not None
    assert df_err.iloc[0]["Submitted Answer"].startswith("AGENT ERROR:")

    def net_fail_submit(url: str, **kwargs: Any) -> _MockResponse:
        raise requests.Timeout("submit timed out")

    status_net, df_net = app.execute_evaluation_and_submit(
        profile,
        agent=offline_agent,
        http_get=ok_questions,
        http_post=net_fail_submit,
    )
    assert "network error" in status_net.lower()
    assert isinstance(df_net, pd.DataFrame)

    if app.gr is None:
        with pytest.raises(ImportError):
            app.build_demo()


def test_build_demo_with_mock_gradio() -> None:
    events: list[str] = []

    class _FakeBlock:
        def __enter__(self) -> _FakeBlock:
            events.append("enter_blocks")
            return self

        def __exit__(self, *args: Any) -> None:
            events.append("exit_blocks")

    class _FakeButton:
        def __init__(self, label: str) -> None:
            self.label = label
            self.clicked_fn: Any = None
            self.outputs: list[Any] = []

        def click(self, fn: Any, outputs: list[Any]) -> None:
            self.clicked_fn = fn
            self.outputs = outputs
            events.append("button_click_wired")

    created_buttons: list[_FakeButton] = []

    class _FakeGradio:
        @staticmethod
        def Blocks() -> _FakeBlock:
            return _FakeBlock()

        @staticmethod
        def Markdown(text: str) -> str:
            events.append("markdown")
            return text

        @staticmethod
        def LoginButton() -> str:
            events.append("login_button")
            return "login"

        @staticmethod
        def Button(label: str) -> _FakeButton:
            btn = _FakeButton(label)
            created_buttons.append(btn)
            return btn

        @staticmethod
        def Textbox(**kwargs: Any) -> dict[str, Any]:
            return kwargs

        @staticmethod
        def DataFrame(**kwargs: Any) -> dict[str, Any]:
            return kwargs

    demo = app.build_demo(gradio_module=_FakeGradio)
    assert isinstance(demo, _FakeBlock)
    assert "login_button" in events
    assert "button_click_wired" in events
    assert created_buttons[0].clicked_fn is app.run_and_submit_all
