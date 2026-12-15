---
title: HF Unit 4 GAIA Agent
emoji: 🧭
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.25.2
app_file: app.py
pinned: false
hf_oauth: true
hf_oauth_expiration_minutes: 480
---

# HF Unit 4 GAIA Agent

A clean-room Python agent for the Hugging Face Agents Course Unit 4 final evaluation (`Final_Assignment_Template`). It connects directly to the official Unit 4 scoring API (`https://agents-course-unit4-scoring.hf.space`), evaluates GAIA benchmark prompts through a LangGraph ReAct workflow or optional `smolagents` backend, normalizes every output to exact-match format, and submits answers through a Gradio OAuth Space.

## Architecture

```mermaid
flowchart LR
    UI["Gradio Space (app.py)"] -->|"GET /questions"| API["Unit 4 Scoring Server"]
    UI -->|"GaiaAgent(question, task_id, file_name)"| PRE["Preprocess Node (Reverse Decoder + File Fetch)"]
    PRE -->|"GET /files/{task_id}"| API
    PRE --> PLAN["LangGraph Planner (HF / Anthropic / Gemini / Offline)"]
    PLAN -->|"Tool Request (steps < max_steps)"| TOOLS["Safe Local Tools"]
    TOOLS --> CALC["safe_calculator (AST Math)"]
    TOOLS --> FILE["inspect_file (CSV / JSON / PY / TXT)"]
    TOOLS --> WIKI["web_search_wikipedia (MediaWiki + DDG)"]
    TOOLS --> PLAN
    PLAN -->|"FINAL ANSWER"| NORM["normalize_gaia_answer()"]
    NORM -->|"POST /submit"| API
```

## Repository layout

- `agent.py`: Root entrypoint exposing `GaiaAgent` and the `BasicAgent` alias required by the Unit 4 template.
- `app.py`: Gradio Blocks Space app implementing `gr.LoginButton()`, `run_and_submit_all(profile)`, DataFrame preview, and exact `/submit` payload formatting. Gradio loads lazily so unit tests run in headless Python environments without installing Gradio.
- `gaia_agent/normalizer.py`: Strict GAIA exact-match post-processor that extracts `FINAL ANSWER:` blocks, removes conversational prefixes, markdown wrappers, quotes, and trailing periods, strips currency symbols and thousands commas on numeric answers, and preserves comma-separated lists.
- `gaia_agent/tools.py`: Deterministic local tools including `safe_calculator` (strict AST whitelist with zero `eval()`), `inspect_file` (directory-confined CSV, JSON, static Python AST, and text inspector), `fetch_task_file`, `web_search_wikipedia` (injectable HTTP transport with DuckDuckGo fallback), and `reverse_text_decoder`.
- `gaia_agent/llm.py`: Pluggable completion adapters for Hugging Face Inference API (`HF_TOKEN`), Anthropic (`ANTHROPIC_API_KEY`), and Google Gemini (`GEMINI_API_KEY`).
- `gaia_agent/orchestrator.py`: Compiled LangGraph `StateGraph` ReAct loop with per-question error isolation, `max_steps` enforcement, optional `AGENT_BACKEND=smolagents` adapter, and a deterministic offline planner for reproducible tests.
- `tests/`: Automated `pytest` suite covering normalization edge cases, AST injection rejection, attachment inspection, multi-hop mock Wikipedia lookups, and the end-to-end `/submit` JSON contract.

## Official scoring server contract

The Space talks to `DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"` using three endpoints:

1. `GET /questions` returns a JSON array of objects containing `task_id`, `question`, and optional `file_name`.
2. `GET /files/{task_id}` downloads the binary or text attachment for a question into a confined temporary workspace.
3. `POST /submit` accepts the exact payload expected by the leaderboard:

```json
{
  "username": "GARLID",
  "agent_code": "https://huggingface.co/spaces/GARLID/hf-unit4-gaia-agent/tree/main",
  "answers": [
    {
      "task_id": "example-task-id",
      "submitted_answer": "42"
    }
  ]
}
```

## Running locally

Copy the example environment file and install dependencies in a clean Python 3.11+ environment:

```bash
cp .env.example .env
pip install -r requirements.txt
```

Set `HF_TOKEN` inside `.env` (or export it in your shell) to run against Hugging Face Inference API. Leave all API keys unset to exercise the deterministic offline planner locally:

```bash
export HF_TOKEN="hf_your_real_token"
export HF_MODEL_ID="Qwen/Qwen2.5-72B-Instruct"
export AGENT_BACKEND="langgraph"
python app.py
```

To run the full test, lint, and security verification suite locally:

```bash
PYTHONPATH=. pytest --cov=gaia_agent --cov=agent --cov-fail-under=85
ruff check .
bandit -r agent.py app.py gaia_agent
```

## Deploying to your Hugging Face Space (`GARLID`) for 30%+ evaluation

1. Create a new Gradio Space under your Hugging Face account `GARLID` (for example `https://huggingface.co/spaces/GARLID/hf-unit4-gaia-agent`) with SDK set to `Gradio`.
2. Push this repository to the Space remote `main` branch. The YAML block at the top of this `README.md` configures Gradio `5.25.2`, `app_file: app.py`, and `hf_oauth: true` automatically.
3. Open Space Settings, go to Variables and secrets, and add a secret named `HF_TOKEN` with a Hugging Face access token that has Inference Providers permission.
4. Optionally add Space variables `HF_MODEL_ID=Qwen/Qwen2.5-72B-Instruct` (or a stronger tool-calling model available on Inference Providers), `AGENT_BACKEND=langgraph`, and `AGENT_MAX_STEPS=6`.
5. Wait for the Space container build to turn green, open the Space page, click the Hugging Face Login button (`GARLID`), and click "Run Evaluation & Submit All Answers".
6. Review the returned status message and answer table. Reaching 30% or higher on the Unit 4 evaluation leaderboard qualifies for the Hugging Face Agents Course Certificate of Excellence.

## Offline benchmark and verification summary

All automated checks run offline with mocked HTTP transports and zero external API calls:

| Benchmark category | Sample test scenario | Tools invoked | Expected exact match | Result |
| --- | --- | --- | --- | --- |
| Arithmetic and math | `What is 15 * (4 + 8) - sqrt(144)?` | `safe_calculator` | `168` | Pass |
| Injection defense | `Calculate __import__('os').system(...)` | `safe_calculator` (blocked) | Rejected cleanly | Pass |
| Obfuscated prompt | Reversed GAIA `"left"` opposite prompt | `reverse_text_decoder` | `right` | Pass |
| CSV attachment | Filtered Electronics revenue total | `fetch_task_file` -> `inspect_file` -> `safe_calculator` | `1550` | Pass |
| JSON attachment | Filtered nested order total | `fetch_task_file` -> `inspect_file` -> `safe_calculator` | `250` | Pass |
| Multi-hop lookup | Capital of Marie Curie's birth country | `web_search_wikipedia` (2 hops) | `Warsaw` | Pass |
| Space `/submit` flow | Full 3-question mock evaluation run | `run_and_submit_all` | Exact JSON payload | Pass |

Verification gate results:

- `pytest`: 79 passed, 0 failed, 0 skipped
- Coverage (`gaia_agent` + `agent`): 91.51% (91.41% including `app.py`)
- `ruff check .`: 0 errors
- `bandit -r agent.py app.py gaia_agent`: 0 issues (0 High, 0 Medium, 0 Low)

## License

MIT License. Copyright (c) 2026 Khalef Abdelmadjid. See [LICENSE](LICENSE).
