"""LangGraph and optional smolagents orchestrator for GAIA Unit 4 questions."""

from __future__ import annotations

import importlib
import json
import os
import re
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from gaia_agent.llm import LLMClient, build_llm_client
from gaia_agent.normalizer import normalize_gaia_answer
from gaia_agent.tools import (
    DEFAULT_API_URL,
    fetch_task_file,
    inspect_file,
    reverse_text_decoder,
    safe_calculator,
    web_search_wikipedia,
)

REACT_SYSTEM_PROMPT = """You are a precise GAIA benchmark evaluation agent.
Available tools:
- safe_calculator: evaluate arithmetic and math expressions (for example: sum([10, 20]), sqrt(144))
- inspect_file: inspect a local CSV, JSON, Python, or text file path
- web_search_wikipedia: search Wikipedia and DuckDuckGo for factual lookup
- reverse_text_decoder: decode reversed or obfuscated text

Reply using ONE of these exact formats:
1. Tool call:
ACTION: <tool_name> | INPUT: <tool_input>
2. Final answer:
FINAL ANSWER: <concise exact answer with no extra commentary>

Never wrap the final answer in sentences. Follow GAIA exact-match rules."""

_ANTONYM_MAP: dict[str, str] = {
    "left": "right",
    "right": "left",
    "up": "down",
    "down": "up",
    "north": "south",
    "south": "north",
    "east": "west",
    "west": "east",
    "hot": "cold",
    "cold": "hot",
    "yes": "no",
    "no": "yes",
    "true": "false",
    "false": "true",
    "black": "white",
    "white": "black",
    "open": "closed",
    "closed": "open",
    "start": "end",
    "end": "start",
    "light": "dark",
    "dark": "light",
    "fast": "slow",
    "slow": "fast",
    "high": "low",
    "low": "high",
    "day": "night",
    "night": "day",
}

_ACTION_LINE_RE = re.compile(
    r"ACTION\s*:\s*([A-Za-z0-9_]+)\s*\|\s*INPUT\s*:\s*(.+)",
    re.IGNORECASE,
)

_MATH_FUNC_RE = re.compile(
    r"\b(?:sqrt|sin|cos|tan|round|abs|sum|min|max|mean|median|floor|ceil|log|log10|exp|pow|factorial)\s*\(",
    re.IGNORECASE,
)

_MATH_TOKEN_RE = re.compile(
    r"(?:__import__\s*\([^)]*\)|"
    r"(?:sqrt|sin|cos|tan|round|abs|sum|min|max|mean|median|floor|ceil|log|log10|exp|pow|factorial)"
    r"\s*\([^?]+\)|"
    r"\(?-?\d+(?:\.\d+)?(?:\s*(?:\*\*|//|[+\-*/%])\s*\(?-?\d+(?:\.\d+)?\)?)+)",
    re.IGNORECASE,
)

_OPPOSITE_RE = re.compile(
    r"opposite\s+of\s+(?:the\s+word\s+)?['\"]?([A-Za-z]+)['\"]?",
    re.IGNORECASE,
)

_REVERSE_QUOTED_RE = re.compile(
    r"reverse\s+(?:the\s+)?(?:string|word|text)\s+['\"]([^'\"]+)['\"]",
    re.IGNORECASE,
)

_WRITE_QUOTED_RE = re.compile(
    r"(?:write|output|return)\s+(?:the\s+word\s+)?['\"]([^'\"]+)['\"]",
    re.IGNORECASE,
)


class GaiaState(TypedDict):
    """State passed through the LangGraph ReAct workflow."""

    question: str
    task_id: str | None
    file_name: str | None
    local_file_path: str | None
    working_question: str
    steps: int
    max_steps: int
    tool_history: list[dict[str, Any]]
    pending_tool: dict[str, str] | None
    raw_answer: str
    final_answer: str
    error: str | None


@dataclass(frozen=True)
class AgentConfig:
    """Configuration for GaiaAgent orchestration."""

    backend: str = "langgraph"
    provider: str = "auto"
    max_steps: int = 6
    api_url: str = DEFAULT_API_URL
    strict_backend: bool = False


def _parse_llm_response(response_text: str) -> tuple[dict[str, str] | None, str | None]:
    """Parse an LLM completion into either a tool action or a final answer."""
    stripped = response_text.strip()
    if not stripped:
        return None, ""

    # Support JSON-formatted tool directives as well as ACTION: ... | INPUT: ...
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            payload = json.loads(stripped)
            if isinstance(payload, dict):
                if "action" in payload and "input" in payload:
                    return (
                        {
                            "name": str(payload["action"]).strip(),
                            "input": str(payload["input"]).strip(),
                        },
                        None,
                    )
                if "final_answer" in payload:
                    return None, str(payload["final_answer"])
        except json.JSONDecodeError:
            pass

    if "FINAL ANSWER:" in stripped.upper():
        return None, stripped

    action_match = _ACTION_LINE_RE.search(stripped)
    if action_match:
        return (
            {
                "name": action_match.group(1).strip(),
                "input": action_match.group(2).strip(),
            },
            None,
        )

    return None, stripped


def _extract_math_expression(question: str) -> str | None:
    """Extract a standalone arithmetic or mathematical expression from a prompt."""
    cleaned = question.strip()
    if "__import__" in cleaned:
        start = cleaned.index("__import__")
        return cleaned[start:].rstrip("?.! ")

    # Match full compound expression after cue phrases such as "Calculate" or "What is".
    cue_match = re.search(
        r"(?:calculate|compute|evaluate|solve|what\s+is)\s+(.+)",
        cleaned,
        re.IGNORECASE,
    )
    if cue_match:
        candidate = cue_match.group(1).strip().rstrip("?.! ")
        # Strip trailing natural-language clauses such as "rounded to 2 decimal places".
        candidate = re.sub(
            r"\s+(?:rounded|to\s+the\s+nearest|as\s+a\s+number).*$",
            "",
            candidate,
            flags=re.IGNORECASE,
        ).strip()
        if (
            candidate
            and (
                _MATH_FUNC_RE.search(candidate)
                or re.search(r"\d\s*(?:\*\*|//|[+\-*/%])\s*\(?\s*\d", candidate)
            )
            and re.fullmatch(r"[A-Za-z0-9_+\-*/%().,\[\]\s]+", candidate)
        ):
            return candidate

    token_match = _MATH_TOKEN_RE.search(cleaned)
    if token_match:
        return token_match.group(0).strip().rstrip("?.! ")

    return None


def _try_numeric(value: Any) -> float | None:
    """Parse a float from a scalar or numeric string."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").lstrip("$€£¥")
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _extract_records_from_inspection(inspection: dict[str, Any]) -> list[dict[str, Any]] | None:
    """Return a list of tabular row dictionaries from CSV or JSON inspection output."""
    file_type = inspection.get("file_type")
    if file_type == "csv":
        rows = inspection.get("rows")
        return rows if isinstance(rows, list) else None
    if file_type == "json":
        data = inspection.get("data")
        if isinstance(data, list) and all(isinstance(item, dict) for item in data):
            return data
        if isinstance(data, dict):
            for value in data.values():
                if (
                    isinstance(value, list)
                    and value
                    and all(isinstance(item, dict) for item in value)
                ):
                    return value
    return None


def _filter_rows_for_question(
    rows: list[dict[str, Any]],
    question_lower: str,
) -> list[dict[str, Any]]:
    """Filter rows by categorical column values mentioned in the question."""
    if not rows:
        return rows
    headers = list(rows[0].keys())
    matched_filters: dict[str, set[str]] = {}

    for header in headers:
        distinct_strings: set[str] = set()
        for row in rows:
            raw = row.get(header)
            if raw is None or isinstance(raw, (int, float, bool)):
                continue
            val = str(raw).strip()
            if len(val) >= 2 and _try_numeric(val) is None:
                distinct_strings.add(val)
        for val in distinct_strings:
            if re.search(rf"\b{re.escape(val.lower())}\b", question_lower):
                matched_filters.setdefault(header, set()).add(val.lower())

    if not matched_filters:
        return rows

    filtered = [
        row
        for row in rows
        if all(
            str(row.get(col, "")).strip().lower() in allowed
            for col, allowed in matched_filters.items()
        )
    ]
    return filtered or rows


def _select_numeric_column(rows: list[dict[str, Any]], question_lower: str) -> str | None:
    """Pick the numeric column best matching the question wording."""
    if not rows:
        return None
    headers = list(rows[0].keys())
    numeric_cols = [
        col
        for col in headers
        if any(_try_numeric(row.get(col)) is not None for row in rows)
    ]
    if not numeric_cols:
        return None

    for col in numeric_cols:
        col_pattern = col.lower().replace("_", " ")
        if col.lower() in question_lower or col_pattern in question_lower:
            return col

    preferred_names = ("total", "amount", "revenue", "sales", "price", "cost", "score", "value")
    for name in preferred_names:
        for col in numeric_cols:
            if name in col.lower():
                return col

    return numeric_cols[-1]


def _select_label_column(rows: list[dict[str, Any]], numeric_col: str) -> str | None:
    """Select the primary non-numeric entity label column in tabular records."""
    if not rows:
        return None
    headers = list(rows[0].keys())
    preferred = ("name", "product", "item", "city", "country", "title", "id", "category")
    for key in preferred:
        for col in headers:
            if col != numeric_col and key in col.lower():
                return col
    for col in headers:
        if col != numeric_col and all(_try_numeric(row.get(col)) is None for row in rows):
            return col
    return headers[0] if headers else None


def _plan_from_inspection(
    question: str,
    inspection: dict[str, Any],
) -> tuple[dict[str, str] | None, str | None]:
    """Plan the next calculator step or direct answer from an inspected file."""
    q_lower = question.lower()
    records = _extract_records_from_inspection(inspection)

    if records is not None:
        filtered = _filter_rows_for_question(records, q_lower)
        if any(phrase in q_lower for phrase in ("how many", "count of", "number of rows")):
            return None, str(len(filtered))

        numeric_col = _select_numeric_column(filtered, q_lower)
        if numeric_col is not None:
            pairs: list[tuple[dict[str, Any], float]] = []
            for row in filtered:
                val = _try_numeric(row.get(numeric_col))
                if val is not None:
                    pairs.append((row, val))

            if pairs:
                values = [val for _, val in pairs]
                asks_entity = bool(
                    re.search(
                        r"\b(?:which|what\s+(?:item|product|city|name|person|store))\b",
                        q_lower,
                    )
                )

                max_words = ("highest", "maximum", "max", "largest", "most")
                if any(word in q_lower for word in max_words):
                    if asks_entity:
                        best_row, _ = max(pairs, key=lambda pair: pair[1])
                        label_col = _select_label_column(filtered, numeric_col)
                        if label_col is not None:
                            return None, str(best_row.get(label_col, ""))
                    return {"name": "safe_calculator", "input": f"max({values!r})"}, None

                min_words = ("lowest", "minimum", "min", "smallest", "least")
                if any(word in q_lower for word in min_words):
                    if asks_entity:
                        low_row, _ = min(pairs, key=lambda pair: pair[1])
                        label_col = _select_label_column(filtered, numeric_col)
                        if label_col is not None:
                            return None, str(low_row.get(label_col, ""))
                    return {"name": "safe_calculator", "input": f"min({values!r})"}, None

                if any(word in q_lower for word in ("average", "mean")):
                    return {"name": "safe_calculator", "input": f"mean({values!r})"}, None

                if "median" in q_lower:
                    return {"name": "safe_calculator", "input": f"median({values!r})"}, None

                if any(word in q_lower for word in ("sum", "total", "combined", "altogether")):
                    return {"name": "safe_calculator", "input": f"sum({values!r})"}, None

    if inspection.get("file_type") == "json" and isinstance(inspection.get("data"), dict):
        data = inspection["data"]
        for key, value in data.items():
            key_matches = key.lower().replace("_", " ") in q_lower or key.lower() in q_lower
            if key_matches and isinstance(value, (str, int, float)):
                return None, str(value)

    if inspection.get("file_type") == "python":
        functions = inspection.get("functions", [])
        if "how many functions" in q_lower or "number of functions" in q_lower:
            return None, str(len(functions))
        if "function" in q_lower and functions:
            return None, ", ".join(functions)

    if inspection.get("file_type") == "text":
        content = str(inspection.get("content", ""))
        if "how many lines" in q_lower:
            return None, str(inspection.get("line_count", 0))
        for line in content.splitlines():
            if ":" in line:
                key, val = line.split(":", 1)
                if key.strip().lower() in q_lower:
                    return None, val.strip()

    return None, ""


def _extract_search_query(question: str) -> str:
    """Derive a clean Wikipedia search query from a factual question."""
    cleaned = question.strip().rstrip("?.! ")
    # Multi-hop patterns: search the inner named entity first.
    inner_patterns = (
        re.compile(r"where\s+(.+?)\s+was\s+(?:born|founded|created)", re.IGNORECASE),
        re.compile(r"birthplace\s+of\s+([A-Z][A-Za-z0-9\s.'-]+)", re.IGNORECASE),
        re.compile(r"capital\s+of\s+([A-Z][A-Za-z0-9\s.'-]+)", re.IGNORECASE),
        re.compile(r"who\s+(?:invented|founded|discovered|wrote|created)\s+(.+)", re.IGNORECASE),
        re.compile(
            r"(?:in\s+what\s+year|when)\s+was\s+(.+?)\s+(?:founded|born|built|established)",
            re.IGNORECASE,
        ),
    )
    for pattern in inner_patterns:
        match = pattern.search(cleaned)
        if match:
            candidate = match.group(1).strip().strip("?.! ")
            if candidate and "the country" not in candidate.lower():
                return candidate

    cleaned = re.sub(
        r"^(?:what\s+is\s+the|who\s+is\s+the|in\s+what\s+year\s+was|when\s+was|where\s+is)\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    return cleaned.strip() or question.strip()


def _detect_bridge_entity(
    question: str,
    snippets: list[dict[str, str]],
    searched: set[str],
) -> str | None:
    """Detect a second-hop entity from Wikipedia search results for multi-hop questions."""
    q_lower = question.lower()
    combined = " ".join(item.get("snippet", "") for item in snippets)

    if "capital of the country where" in q_lower or "country where" in q_lower:
        match = re.search(
            r"born\s+in\s+(?:[A-Z][a-z]+,\s+)?([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)",
            combined,
        )
        if match:
            country = match.group(1).strip()
            if country.lower() not in searched:
                return country

    if "year" in q_lower and "birthplace" in q_lower:
        match = re.search(
            r"born\s+in\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)",
            combined,
        )
        if match:
            place = match.group(1).strip()
            if place.lower() not in searched:
                return place

    if "population of the capital" in q_lower:
        match = re.search(
            r"capital\s+(?:city\s+)?is\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)",
            combined,
        )
        if match:
            city = match.group(1).strip()
            if city.lower() not in searched:
                return city

    return None


def _extract_fact_from_snippets(question: str, snippets: list[dict[str, str]]) -> str:
    """Extract a concise factual answer from Wikipedia or DuckDuckGo snippets."""
    q_lower = question.lower()
    combined = " ".join(item.get("snippet", "") for item in snippets)

    if "what year" in q_lower or "when was" in q_lower:
        year_match = re.search(r"\b(1[0-9]{3}|20[0-9]{2})\b", combined)
        if year_match:
            return year_match.group(1)

    if "capital" in q_lower:
        cap_match = re.search(
            r"capital\s+(?:city\s+)?(?:is|of\s+[A-Za-z\s]+\s+is)\s+([A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+)?)",
            combined,
        )
        if cap_match:
            return cap_match.group(1).strip()

    if "population" in q_lower:
        pop_match = re.search(
            r"population\s+(?:of\s+|is\s+)?(?:approximately\s+|about\s+)?([0-9][0-9,\.]+)",
            combined,
            re.IGNORECASE,
        )
        if pop_match:
            return pop_match.group(1).strip()

    if q_lower.startswith("who "):
        who_match = re.search(
            r"(?:invented|founded|discovered|created|written)\s+by\s+"
            r"([A-Z][A-Za-z-]+(?:\s+[A-Z][A-Za-z-]+){1,2})",
            combined,
        )
        if who_match:
            return who_match.group(1).strip()

    if snippets:
        return snippets[0].get("title", "") or snippets[0].get("snippet", "")
    return ""


class GaiaAgent:
    """GAIA Unit 4 benchmark agent with LangGraph ReAct and optional smolagents support."""

    def __init__(
        self,
        config: AgentConfig | None = None,
        *,
        backend: str | None = None,
        provider: str | None = None,
        max_steps: int | None = None,
        api_url: str | None = None,
        llm_client: LLMClient | None = None,
        http_get: Callable[..., Any] | None = None,
        work_dir: str | Path | None = None,
        smolagents_model: Any | None = None,
        strict_backend: bool | None = None,
    ) -> None:
        base = config or AgentConfig(
            backend=os.getenv("AGENT_BACKEND", "langgraph"),
            provider="auto",
            max_steps=int(os.getenv("AGENT_MAX_STEPS", "6")),
            api_url=os.getenv("GAIA_API_URL", DEFAULT_API_URL),
        )
        self.backend = (backend or base.backend).strip().lower()
        if self.backend not in {"langgraph", "smolagents"}:
            raise ValueError(
                f"Unsupported backend: {self.backend!r}. Use 'langgraph' or 'smolagents'."
            )

        self.provider = (provider or base.provider).strip().lower()
        self.max_steps = max(1, max_steps if max_steps is not None else base.max_steps)
        self.api_url = api_url or base.api_url
        self.strict_backend = (
            strict_backend if strict_backend is not None else base.strict_backend
        )
        self.http_get = http_get
        self.smolagents_model = smolagents_model
        self.work_dir = (
            Path(work_dir).resolve()
            if work_dir is not None
            else Path(tempfile.mkdtemp(prefix="gaia_agent_")).resolve()
        )
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.llm_client = (
            llm_client if llm_client is not None else build_llm_client(provider=self.provider)
        )
        self._graph = self._compile_langgraph()

    def _compile_langgraph(self) -> Any:
        """Build and compile the LangGraph StateGraph ReAct workflow."""
        workflow: StateGraph[GaiaState] = StateGraph(GaiaState)
        workflow.add_node("preprocess", self._preprocess_node)
        workflow.add_node("planner", self._plan_node)
        workflow.add_node("tools", self._tool_node)
        workflow.add_node("finalize", self._finalize_node)

        workflow.add_edge(START, "preprocess")
        workflow.add_edge("preprocess", "planner")
        workflow.add_conditional_edges(
            "planner",
            self._route_after_plan,
            {"tools": "tools", "finalize": "finalize"},
        )
        workflow.add_edge("tools", "planner")
        workflow.add_edge("finalize", END)
        return workflow.compile()

    def _preprocess_node(self, state: GaiaState) -> dict[str, Any]:
        """Decode obfuscated reversed prompts and fetch task attachments when present."""
        question = state["question"]
        history = list(state["tool_history"])
        working_question = question
        local_file_path = state.get("local_file_path")

        decoded_info = reverse_text_decoder(question)
        if decoded_info["detected"]:
            working_question = decoded_info["decoded"]
            history.append(
                {
                    "tool": "reverse_text_decoder",
                    "input": question,
                    "ok": True,
                    "output": decoded_info,
                }
            )

        file_name = state.get("file_name")
        task_id = state.get("task_id")
        if not local_file_path and file_name and task_id:
            try:
                downloaded = fetch_task_file(
                    task_id=task_id,
                    file_name=file_name,
                    api_url=self.api_url,
                    target_dir=self.work_dir,
                    http_get=self.http_get,
                )
                local_file_path = str(downloaded)
                history.append(
                    {
                        "tool": "fetch_task_file",
                        "input": f"{task_id}/{file_name}",
                        "ok": True,
                        "output": local_file_path,
                    }
                )
            except Exception as exc:
                history.append(
                    {
                        "tool": "fetch_task_file",
                        "input": f"{task_id}/{file_name}",
                        "ok": False,
                        "error": str(exc),
                    }
                )

        return {
            "working_question": working_question,
            "local_file_path": local_file_path,
            "tool_history": history,
        }

    def _plan_with_llm(self, state: GaiaState) -> dict[str, Any]:
        """Invoke the configured LLM client to select the next tool or final answer."""
        if self.llm_client is None:
            return {"pending_tool": None, "raw_answer": ""}

        history_lines: list[str] = []
        for idx, entry in enumerate(state["tool_history"], start=1):
            payload = entry.get("output") if entry.get("ok") else f"ERROR: {entry.get('error')}"
            history_lines.append(f"Step {idx} ({entry['tool']}): {payload}")

        attachment_note = (
            f"\nLocal attachment path: {state['local_file_path']}"
            if state.get("local_file_path")
            else ""
        )
        history_block = "\n".join(history_lines) if history_lines else "None yet."
        user_prompt = (
            f"Question: {state['working_question']}{attachment_note}\n"
            f"Steps used: {state['steps']} of {state['max_steps']}\n"
            f"Tool observations:\n{history_block}\n"
            "Choose either ACTION or FINAL ANSWER."
        )

        response = self.llm_client.complete(REACT_SYSTEM_PROMPT, user_prompt)
        pending_tool, raw_answer = _parse_llm_response(response)
        if pending_tool is not None and state["steps"] < state["max_steps"]:
            return {"pending_tool": pending_tool}
        return {"pending_tool": None, "raw_answer": raw_answer or ""}

    def _plan_offline(self, state: GaiaState) -> dict[str, Any]:
        """Deterministic offline ReAct planner for reproducible local testing."""
        question = state["working_question"]
        history = state["tool_history"]
        local_file_path = state.get("local_file_path")

        # 1. If a calculator call just finished, finalize with its output.
        if history and history[-1]["tool"] == "safe_calculator":
            last = history[-1]
            if last["ok"]:
                return {"pending_tool": None, "raw_answer": str(last["output"])}
            return {
                "pending_tool": None,
                "raw_answer": "",
                "error": str(last.get("error", "Calculation failed")),
            }

        # 2. If an attachment exists, inspect it first, then reason over its structured contents.
        if local_file_path:
            inspections = [h for h in history if h["tool"] == "inspect_file" and h["ok"]]
            if not inspections:
                return {
                    "pending_tool": {"name": "inspect_file", "input": local_file_path},
                }
            pending, answer = _plan_from_inspection(question, inspections[-1]["output"])
            if pending is not None and state["steps"] < state["max_steps"]:
                return {"pending_tool": pending}
            return {"pending_tool": None, "raw_answer": answer or ""}

        # 3. Direct reversed-text or string-puzzle instructions.
        opp_match = _OPPOSITE_RE.search(question)
        if opp_match:
            word = opp_match.group(1).lower()
            if word in _ANTONYM_MAP:
                return {"pending_tool": None, "raw_answer": _ANTONYM_MAP[word]}

        rev_quoted = _REVERSE_QUOTED_RE.search(question)
        if rev_quoted:
            return {"pending_tool": None, "raw_answer": rev_quoted.group(1)[::-1]}

        if any(h["tool"] == "reverse_text_decoder" and h["ok"] for h in history):
            write_match = _WRITE_QUOTED_RE.search(question)
            if write_match:
                return {"pending_tool": None, "raw_answer": write_match.group(1)}

        # 4. Mathematical expression evaluation via safe_calculator.
        math_expr = _extract_math_expression(question)
        if math_expr is not None:
            return {"pending_tool": {"name": "safe_calculator", "input": math_expr}}

        # 5. Wikipedia/DuckDuckGo single-hop and multi-hop factual lookup.
        search_entries = [h for h in history if h["tool"] == "web_search_wikipedia"]
        if not search_entries:
            query = _extract_search_query(question)
            return {"pending_tool": {"name": "web_search_wikipedia", "input": query}}

        latest_snippets: list[dict[str, str]] = (
            search_entries[-1]["output"] if search_entries[-1]["ok"] else []
        )
        searched_queries = {entry["input"].strip().lower() for entry in search_entries}
        bridge_entity = _detect_bridge_entity(question, latest_snippets, searched_queries)
        if bridge_entity and state["steps"] < state["max_steps"]:
            return {"pending_tool": {"name": "web_search_wikipedia", "input": bridge_entity}}

        answer = _extract_fact_from_snippets(question, latest_snippets)
        return {"pending_tool": None, "raw_answer": answer}

    def _plan_node(self, state: GaiaState) -> dict[str, Any]:
        """Route planning to the configured LLM or deterministic offline planner."""
        if state["steps"] >= state["max_steps"] and state.get("raw_answer"):
            return {"pending_tool": None}
        if self.llm_client is not None:
            return self._plan_with_llm(state)
        return self._plan_offline(state)

    def _inspect_confined_file(
        self,
        raw_path: str,
        *,
        allowed_external_file: str | None = None,
    ) -> dict[str, Any]:
        """Inspect a file strictly inside work_dir or an exact caller-supplied attachment."""
        candidate = Path(raw_path).resolve()
        work_root = self.work_dir.resolve()
        if candidate.is_relative_to(work_root):
            return inspect_file(candidate, base_dir=work_root)
        if allowed_external_file:
            trusted = Path(allowed_external_file).resolve()
            if candidate == trusted:
                return inspect_file(candidate, base_dir=trusted.parent)
        raise ValueError("Access denied: file path is outside the allowed workspace.")

    def _tool_node(self, state: GaiaState) -> dict[str, Any]:
        """Execute a pending tool safely and append its observation to state."""
        pending = state.get("pending_tool")
        history = list(state["tool_history"])
        steps = state["steps"] + 1
        if not pending:
            return {"pending_tool": None, "steps": steps}

        tool_name = pending["name"].strip().lower()
        tool_input = pending["input"]

        try:
            if tool_name == "safe_calculator":
                output: Any = safe_calculator(tool_input)
            elif tool_name == "inspect_file":
                output = self._inspect_confined_file(
                    tool_input,
                    allowed_external_file=state.get("local_file_path"),
                )
            elif tool_name == "web_search_wikipedia":
                output = web_search_wikipedia(tool_input, http_get=self.http_get)
            elif tool_name == "reverse_text_decoder":
                output = reverse_text_decoder(tool_input)
            else:
                raise ValueError(f"Unknown tool: {tool_name}")

            history.append(
                {
                    "tool": tool_name,
                    "input": tool_input,
                    "ok": True,
                    "output": output,
                }
            )
        except Exception as exc:
            history.append(
                {
                    "tool": tool_name,
                    "input": tool_input,
                    "ok": False,
                    "error": str(exc),
                }
            )

        return {"tool_history": history, "pending_tool": None, "steps": steps}

    def _finalize_node(self, state: GaiaState) -> dict[str, Any]:
        """Normalize the final raw answer under GAIA exact-match rules."""
        return {"final_answer": normalize_gaia_answer(state.get("raw_answer", ""))}

    def _route_after_plan(self, state: GaiaState) -> str:
        """Select whether to invoke a tool or finalize the response."""
        if state.get("pending_tool") and state["steps"] < state["max_steps"]:
            return "tools"
        return "finalize"

    def _run_smolagents(
        self,
        question: str,
        *,
        local_file_path: str | None = None,
    ) -> dict[str, Any]:
        """Run the optional smolagents ToolCallingAgent backend when installed."""
        try:
            smol = importlib.import_module("smolagents")
        except ImportError as exc:
            if self.strict_backend:
                raise ImportError(
                    "smolagents is not installed. Install it with `pip install smolagents`."
                ) from exc
            return self._run_langgraph(question, local_file_path=local_file_path)

        model = self.smolagents_model
        if model is None:
            hf_token = os.getenv("HF_TOKEN")
            if hf_token and hasattr(smol, "InferenceClientModel"):
                model = smol.InferenceClientModel(
                    model_id=os.getenv("HF_MODEL_ID", "Qwen/Qwen2.5-72B-Instruct"),
                    token=hf_token,
                )
            elif self.strict_backend:
                raise ValueError("smolagents backend requires smolagents_model or HF_TOKEN.")
            else:
                return self._run_langgraph(question, local_file_path=local_file_path)

        tool_decorator = getattr(smol, "tool", lambda fn: fn)

        @tool_decorator
        def calc_tool(expression: str) -> str:
            """Evaluate a mathematical expression safely."""
            return safe_calculator(expression)

        @tool_decorator
        def file_tool(file_path: str) -> str:
            """Inspect a local CSV, JSON, Python, or text file inside the allowed workspace."""
            return json.dumps(
                self._inspect_confined_file(
                    file_path,
                    allowed_external_file=local_file_path,
                )
            )

        @tool_decorator
        def wiki_tool(query: str) -> str:
            """Search Wikipedia or DuckDuckGo for factual context."""
            return json.dumps(web_search_wikipedia(query, http_get=self.http_get))

        @tool_decorator
        def reverse_tool(text: str) -> str:
            """Decode reversed or obfuscated text."""
            return json.dumps(reverse_text_decoder(text))

        agent = smol.ToolCallingAgent(
            tools=[calc_tool, file_tool, wiki_tool, reverse_tool],
            model=model,
            max_steps=self.max_steps,
        )
        prompt = question
        if local_file_path:
            prompt = f"{question}\nLocal attachment path: {local_file_path}"
        raw = str(agent.run(prompt))
        return {
            "answer": normalize_gaia_answer(raw),
            "raw_answer": raw,
            "steps": 1,
            "tool_history": [],
            "backend": "smolagents",
            "error": None,
        }

    def _run_langgraph(
        self,
        question: str,
        *,
        task_id: str | None = None,
        file_name: str | None = None,
        local_file_path: str | None = None,
    ) -> dict[str, Any]:
        """Execute the compiled LangGraph workflow and return trace metadata."""
        initial_state: GaiaState = {
            "question": question,
            "task_id": task_id,
            "file_name": file_name,
            "local_file_path": local_file_path,
            "working_question": question,
            "steps": 0,
            "max_steps": self.max_steps,
            "tool_history": [],
            "pending_tool": None,
            "raw_answer": "",
            "final_answer": "",
            "error": None,
        }
        final_state = self._graph.invoke(initial_state)
        return {
            "answer": final_state["final_answer"],
            "raw_answer": final_state["raw_answer"],
            "steps": final_state["steps"],
            "tool_history": final_state["tool_history"],
            "backend": "langgraph",
            "error": final_state.get("error"),
        }

    def solve_with_trace(
        self,
        question: str,
        *,
        task_id: str | None = None,
        file_name: str | None = None,
        local_file_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Solve a single GAIA question and return normalized answer plus execution trace."""
        path_str = str(Path(local_file_path).resolve()) if local_file_path is not None else None
        try:
            if self.backend == "smolagents":
                if not path_str and file_name and task_id:
                    fetched = fetch_task_file(
                        task_id=task_id,
                        file_name=file_name,
                        api_url=self.api_url,
                        target_dir=self.work_dir,
                        http_get=self.http_get,
                    )
                    path_str = str(fetched)
                return self._run_smolagents(question, local_file_path=path_str)
            return self._run_langgraph(
                question,
                task_id=task_id,
                file_name=file_name,
                local_file_path=path_str,
            )
        except Exception as exc:
            return {
                "answer": "",
                "raw_answer": "",
                "steps": 0,
                "tool_history": [],
                "backend": self.backend,
                "error": str(exc),
            }

    def __call__(
        self,
        question: str,
        *,
        task_id: str | None = None,
        file_name: str | None = None,
        local_file_path: str | Path | None = None,
    ) -> str:
        """Callable entrypoint matching the Hugging Face Unit 4 Space template."""
        result = self.solve_with_trace(
            question,
            task_id=task_id,
            file_name=file_name,
            local_file_path=local_file_path,
        )
        return str(result["answer"])
