"""Hugging Face Space Gradio app for Agents Course Unit 4 GAIA evaluation."""

from __future__ import annotations

import importlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import pandas as pd
import requests

from agent import BasicAgent
from gaia_agent.tools import DEFAULT_API_URL

DEFAULT_AGENT_CODE_URL = "https://huggingface.co/spaces/GARLID/hf-unit4-gaia-agent/tree/main"


def _load_gradio() -> Any | None:
    """Import gradio lazily so unit tests run cleanly without gradio installed."""
    try:
        return importlib.import_module("gradio")
    except ImportError:
        return None


gr = _load_gradio()

if gr is not None and hasattr(gr, "OAuthProfile"):
    OAuthProfile = gr.OAuthProfile
else:

    @dataclass
    class OAuthProfile:  # type: ignore[no-redef]
        """Fallback OAuthProfile container used when gradio is unavailable."""

        username: str


def resolve_agent_code_url() -> str:
    """Resolve the public Space code URL sent in the Unit 4 submission payload."""
    space_id = os.getenv("SPACE_ID", "").strip()
    if space_id:
        return f"https://huggingface.co/spaces/{space_id}/tree/main"
    return os.getenv("AGENT_CODE_URL", DEFAULT_AGENT_CODE_URL).strip()


def execute_evaluation_and_submit(
    profile: OAuthProfile | None,
    *,
    api_url: str | None = None,
    agent: Any | None = None,
    http_get: Callable[..., Any] | None = None,
    http_post: Callable[..., Any] | None = None,
) -> tuple[str, pd.DataFrame | None]:
    """Fetch GAIA Unit 4 questions, run the agent, and submit answers for scoring."""
    raw_username = getattr(profile, "username", None) if profile is not None else None
    username = str(raw_username).strip() if raw_username else ""
    if not username:
        return (
            "Please log in to Hugging Face using the button above before running the evaluation.",
            None,
        )

    base_url = (api_url or os.getenv("GAIA_API_URL", DEFAULT_API_URL)).rstrip("/")
    questions_url = f"{base_url}/questions"
    submit_url = f"{base_url}/submit"
    agent_code = resolve_agent_code_url()

    getter = http_get or requests.get
    poster = http_post or requests.post

    try:
        eval_agent = agent if agent is not None else BasicAgent(api_url=base_url, http_get=getter)
    except Exception as exc:
        return f"Error initializing agent: {exc}", None

    try:
        response = getter(questions_url, timeout=20)
        response.raise_for_status()
        questions_data = response.json()
    except requests.exceptions.RequestException as exc:
        return f"Error fetching questions from {questions_url}: {exc}", None
    except ValueError as exc:
        return f"Invalid JSON received from {questions_url}: {exc}", None

    if not isinstance(questions_data, list) or not questions_data:
        return "Fetched questions list is empty or invalid.", None

    answers_payload: list[dict[str, str]] = []
    results_log: list[dict[str, str]] = []

    for item in questions_data:
        if not isinstance(item, dict):
            continue
        task_id = item.get("task_id")
        question_text = item.get("question")
        file_name = item.get("file_name")
        if not task_id or not question_text:
            continue

        try:
            submitted_answer = str(
                eval_agent(
                    str(question_text),
                    task_id=str(task_id),
                    file_name=str(file_name) if file_name else None,
                )
            )
        except Exception as exc:
            submitted_answer = f"AGENT ERROR: {exc}"

        answers_payload.append(
            {
                "task_id": str(task_id),
                "submitted_answer": submitted_answer,
            }
        )
        results_log.append(
            {
                "Task ID": str(task_id),
                "Question": str(question_text),
                "Submitted Answer": submitted_answer,
            }
        )

    results_df = pd.DataFrame(results_log)
    if not answers_payload:
        return "Agent did not produce any answers to submit.", results_df

    submission_data = {
        "username": username,
        "agent_code": agent_code,
        "answers": answers_payload,
    }

    try:
        submit_response = poster(submit_url, json=submission_data, timeout=60)
        submit_response.raise_for_status()
        result_data = submit_response.json()
    except requests.exceptions.HTTPError as exc:
        detail = getattr(getattr(exc, "response", None), "text", str(exc))
        return f"Submission failed with HTTP error: {detail}", results_df
    except requests.exceptions.RequestException as exc:
        return f"Submission failed due to network error: {exc}", results_df
    except ValueError as exc:
        return f"Submission returned invalid JSON: {exc}", results_df

    score = result_data.get("score", "N/A")
    correct_count = result_data.get("correct_count", "?")
    total_attempted = result_data.get("total_attempted", len(answers_payload))
    server_message = result_data.get("message", "Submission received.")
    final_status = (
        "Submission Successful!\n"
        f"User: {result_data.get('username', username)}\n"
        f"Overall Score: {score}% ({correct_count}/{total_attempted} correct)\n"
        f"Message: {server_message}"
    )
    return final_status, results_df


def run_and_submit_all(profile: OAuthProfile | None) -> tuple[str, pd.DataFrame | None]:
    """Gradio callback matching the official Hugging Face Unit 4 template."""
    return execute_evaluation_and_submit(profile)


# Preserve runtime OAuthProfile annotation when Gradio is installed for HF OAuth injection.
run_and_submit_all.__annotations__["profile"] = OAuthProfile | None


def build_demo(gradio_module: Any | None = None) -> Any:
    """Construct the Hugging Face Space Gradio Blocks application."""
    g = gradio_module if gradio_module is not None else (gr or _load_gradio())
    if g is None:
        raise ImportError(
            "gradio is required to launch the Space UI. Install it with `pip install gradio`."
        )

    with g.Blocks() as demo:
        g.Markdown("# Hugging Face Agents Course Unit 4: GAIA Evaluation Agent")
        g.Markdown(
            "Log in with your Hugging Face account, then run the full GAIA Unit 4 "
            "evaluation and submit all normalized answers to the scoring server."
        )
        g.LoginButton()
        run_button = g.Button("Run Evaluation & Submit All Answers")
        status_output = g.Textbox(
            label="Run Status / Submission Result",
            lines=5,
            interactive=False,
        )
        results_table = g.DataFrame(
            label="Questions and Agent Answers",
            wrap=True,
        )
        run_button.click(
            fn=run_and_submit_all,
            outputs=[status_output, results_table],
        )

    return demo


if __name__ == "__main__":
    demo_app = build_demo()
    demo_app.launch()
