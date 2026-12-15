"""Safe, deterministic local tools for GAIA benchmark reasoning."""

from __future__ import annotations

import ast
import csv
import html
import json
import math
import operator
import re
import statistics
import tempfile
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

DEFAULT_API_URL = "https://agents-course-unit4-scoring.hf.space"
USER_AGENT = "hf-unit4-gaia-agent/1.0 (+https://huggingface.co/spaces)"

_MAX_EXPR_LENGTH = 500
_MAX_AST_NODES = 120
_MAX_EXPONENT = 1000
_MAX_FACTORIAL_N = 170

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_MATH_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}

_SINGLE_ARG_FUNCS: dict[str, Callable[[float], float]] = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "abs": abs,
    "floor": math.floor,
    "ceil": math.ceil,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
}

_SEQUENCE_FUNCS: dict[str, Callable[[list[float]], float]] = {
    "sum": sum,
    "min": min,
    "max": max,
    "mean": statistics.mean,
    "median": statistics.median,
}

_SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_CONTENT_DISPOSITION_RE = re.compile(r'filename="?([^";]+)"?', re.IGNORECASE)

_COMMON_ENGLISH_WORDS = frozenset(
    {
        "the",
        "and",
        "you",
        "this",
        "that",
        "with",
        "from",
        "have",
        "write",
        "answer",
        "sentence",
        "word",
        "opposite",
        "understand",
        "what",
        "where",
        "when",
        "which",
        "who",
        "how",
        "many",
        "total",
        "number",
        "left",
        "right",
        "return",
        "give",
        "find",
        "name",
        "only",
    }
)


def _safe_pow(base: float, exp: float) -> float:
    """Compute base ** exp with strict bounds against resource exhaustion."""
    if abs(exp) > _MAX_EXPONENT:
        raise ValueError("Exponent exceeds safe calculation limit.")
    abs_base = abs(base)
    if abs_base > 1 and exp > 0 and exp * math.log10(abs_base) > 100:
        raise ValueError("Power result would exceed safe calculation limit.")
    if abs_base > 1_000_000 and exp > 12:
        raise ValueError("Power result would exceed safe calculation limit.")
    return base**exp


def _safe_factorial(value: float) -> int:
    """Compute factorial for bounded non-negative integers."""
    if isinstance(value, bool) or int(value) != value or value < 0:
        raise ValueError("factorial requires a non-negative integer.")
    n = int(value)
    if n > _MAX_FACTORIAL_N:
        raise ValueError("factorial argument exceeds safe calculation limit.")
    return math.factorial(n)


def _flatten_numeric_args(args: list[Any], func_name: str) -> list[float]:
    """Flatten either a single list/tuple argument or positional numbers."""
    if not args:
        raise ValueError(f"{func_name} requires at least one argument.")
    items = list(args[0]) if len(args) == 1 and isinstance(args[0], (list, tuple)) else args
    if not items:
        raise ValueError(f"{func_name} requires a non-empty sequence.")
    numbers: list[float] = []
    for item in items:
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{func_name} accepts numeric arguments only.")
        numbers.append(item)
    return numbers


def _eval_ast_node(node: ast.AST) -> Any:
    """Recursively evaluate a whitelisted mathematical AST node."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("Only numeric constants are supported.")
        return node.value

    if isinstance(node, ast.Name):
        if node.id in _MATH_CONSTANTS:
            return _MATH_CONSTANTS[node.id]
        raise ValueError(f"Unknown or disallowed identifier: {node.id}")

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        operand = _eval_ast_node(node.operand)
        if not isinstance(operand, (int, float)):
            raise ValueError("Unary operators require a numeric operand.")
        return op_fn(operand)

    if isinstance(node, ast.BinOp):
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
            raise ValueError("Binary operators require numeric operands.")
        if isinstance(node.op, ast.Pow):
            return _safe_pow(left, right)
        op_fn = _BINARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {type(node.op).__name__}")
        return op_fn(left, right)

    if isinstance(node, (ast.List, ast.Tuple)):
        elements = [_eval_ast_node(elt) for elt in node.elts]
        for elt in elements:
            if isinstance(elt, bool) or not isinstance(elt, (int, float)):
                raise ValueError("Sequences must contain numbers only.")
        return elements

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Attribute and dynamic calls are disallowed.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in safe_calculator.")
        func_name = node.func.id
        evaluated_args = [_eval_ast_node(arg) for arg in node.args]

        if func_name in _SINGLE_ARG_FUNCS:
            if len(evaluated_args) != 1 or not isinstance(evaluated_args[0], (int, float)):
                raise ValueError(f"{func_name} requires exactly one numeric argument.")
            return _SINGLE_ARG_FUNCS[func_name](evaluated_args[0])

        if func_name == "factorial":
            if len(evaluated_args) != 1 or not isinstance(evaluated_args[0], (int, float)):
                raise ValueError("factorial requires exactly one numeric argument.")
            return _safe_factorial(evaluated_args[0])

        if func_name == "round":
            if len(evaluated_args) == 1 and isinstance(evaluated_args[0], (int, float)):
                return round(evaluated_args[0])
            if (
                len(evaluated_args) == 2
                and isinstance(evaluated_args[0], (int, float))
                and isinstance(evaluated_args[1], int)
                and not isinstance(evaluated_args[1], bool)
            ):
                return round(evaluated_args[0], evaluated_args[1])
            raise ValueError("round requires (number) or (number, integer_digits).")

        if func_name == "pow":
            if (
                len(evaluated_args) != 2
                or not isinstance(evaluated_args[0], (int, float))
                or not isinstance(evaluated_args[1], (int, float))
            ):
                raise ValueError("pow requires exactly two numeric arguments.")
            return _safe_pow(evaluated_args[0], evaluated_args[1])

        if func_name in _SEQUENCE_FUNCS:
            numbers = _flatten_numeric_args(evaluated_args, func_name)
            return _SEQUENCE_FUNCS[func_name](numbers)

        raise ValueError(f"Disallowed function call: {func_name}")

    raise ValueError(f"Unsupported syntax node: {type(node).__name__}")


def _format_numeric_result(value: int | float) -> str:
    """Format an integer or float cleanly without floating-point artifacts."""
    if isinstance(value, int) and not isinstance(value, bool):
        return str(value)
    if not math.isfinite(value):
        raise ValueError("Calculation produced a non-finite result.")
    if float(value).is_integer() and abs(value) < 1e15:
        return str(int(value))

    # Round to 10 significant decimal places to strip IEEE-754 representation noise.
    rounded = round(float(value), 10)
    if float(rounded).is_integer() and abs(rounded) < 1e15:
        return str(int(rounded))
    text = format(Decimal(str(rounded)).normalize(), "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if text in {"-0", ""} else text


def safe_calculator(expression: str) -> str:
    """Evaluate a math expression safely using Python's AST without eval().

    Supports arithmetic operators, powers, constants (``pi``, ``e``, ``tau``),
    and whitelisted functions (``sqrt``, ``sin``, ``cos``, ``tan``, ``round``,
    ``abs``, ``sum``, ``min``, ``max``, ``mean``, ``median``, ``floor``,
    ``ceil``, ``log``, ``log10``, ``exp``, ``pow``, ``factorial``).
    """
    if not isinstance(expression, str) or not expression.strip():
        raise ValueError("Expression must be a non-empty string.")
    cleaned = expression.strip()
    if len(cleaned) > _MAX_EXPR_LENGTH:
        raise ValueError("Expression exceeds maximum allowed length.")

    try:
        parsed = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid mathematical expression: {exc.msg}") from exc

    node_count = sum(1 for _ in ast.walk(parsed))
    if node_count > _MAX_AST_NODES:
        raise ValueError("Expression exceeds maximum AST complexity.")

    result = _eval_ast_node(parsed)
    if isinstance(result, bool) or not isinstance(result, (int, float)):
        raise ValueError("Expression must evaluate to a single number.")
    return _format_numeric_result(result)


def _try_float(value: Any) -> float | None:
    """Parse a numeric value from a CSV cell or JSON scalar."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    cleaned = str(value).strip().replace(",", "").lstrip("$€£¥")
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _summarize_table_columns(rows: list[dict[str, Any]], headers: list[str]) -> dict[str, Any]:
    """Compute numeric summary statistics per column for tabular rows."""
    summary: dict[str, Any] = {}
    for header in headers:
        values: list[float] = []
        for row in rows:
            parsed = _try_float(row.get(header))
            if parsed is not None:
                values.append(parsed)
        if values:
            summary[header] = {
                "count": len(values),
                "sum": round(sum(values), 10),
                "min": min(values),
                "max": max(values),
                "mean": round(statistics.mean(values), 10),
                "median": round(statistics.median(values), 10),
            }
    return summary


def inspect_file(
    file_path: str | Path,
    base_dir: str | Path | None = None,
    max_bytes: int = 524_288,
) -> dict[str, Any]:
    """Safely inspect a local CSV, JSON, Python, or plain-text file.

    Enforces optional directory confinement via ``base_dir`` and rejects files
    larger than ``max_bytes``. Python files are parsed statically with ``ast``
    and never executed.
    """
    resolved = Path(file_path).resolve()
    if base_dir is not None:
        resolved_base = Path(base_dir).resolve()
        if not resolved.is_relative_to(resolved_base):
            raise PermissionError(
                f"Access denied: {resolved.name} is outside allowed directory."
            )

    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"File not found: {resolved}")

    file_size = resolved.stat().st_size
    if file_size > max_bytes:
        raise ValueError(f"File size ({file_size} bytes) exceeds limit ({max_bytes} bytes).")

    suffix = resolved.suffix.lower()
    raw_text = resolved.read_text(encoding="utf-8", errors="replace")

    if suffix == ".csv":
        reader = csv.DictReader(raw_text.splitlines())
        headers = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
        numeric_summary = _summarize_table_columns(rows, headers)
        return {
            "file_type": "csv",
            "file_name": resolved.name,
            "headers": headers,
            "row_count": len(rows),
            "rows": rows,
            "numeric_summary": numeric_summary,
            "preview": rows[:5],
        }

    if suffix == ".json":
        data = json.loads(raw_text)
        summary: dict[str, Any] = {"root_type": type(data).__name__}
        if isinstance(data, dict):
            summary["keys"] = list(data.keys())
            summary["length"] = len(data)
        elif isinstance(data, list):
            summary["length"] = len(data)
            if data and isinstance(data[0], dict):
                headers = list(data[0].keys())
                summary["headers"] = headers
                summary["numeric_summary"] = _summarize_table_columns(data, headers)
        return {
            "file_type": "json",
            "file_name": resolved.name,
            "data": data,
            "summary": summary,
        }

    if suffix == ".py":
        functions: list[str] = []
        classes: list[str] = []
        try:
            tree = ast.parse(raw_text)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    functions.append(node.name)
                elif isinstance(node, ast.ClassDef):
                    classes.append(node.name)
        except SyntaxError:
            functions = []
            classes = []
        return {
            "file_type": "python",
            "file_name": resolved.name,
            "line_count": len(raw_text.splitlines()),
            "functions": sorted(set(functions)),
            "classes": sorted(set(classes)),
            "content": raw_text,
        }

    return {
        "file_type": "text",
        "file_name": resolved.name,
        "line_count": len(raw_text.splitlines()),
        "char_count": len(raw_text),
        "content": raw_text,
    }


def _sanitize_filename(candidate: str | None, fallback: str) -> str:
    """Reduce a filename candidate to a safe single-segment basename."""
    if not candidate:
        return fallback
    basename = Path(candidate.replace("\\", "/")).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]", "_", basename).lstrip(".")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned


def fetch_task_file(
    task_id: str,
    file_name: str | None = None,
    api_url: str = DEFAULT_API_URL,
    target_dir: str | Path | None = None,
    http_get: Callable[..., Any] | None = None,
    timeout: int = 30,
    max_bytes: int = 5_242_880,
) -> Path:
    """Download a GAIA task attachment from ``/files/{task_id}`` into a confined folder."""
    cleaned_id = task_id.strip()
    if not cleaned_id or ".." in cleaned_id or not _SAFE_TASK_ID_RE.match(cleaned_id):
        raise ValueError(f"Invalid task_id: {task_id!r}")

    base_path = (
        Path(target_dir).resolve()
        if target_dir is not None
        else Path(tempfile.mkdtemp(prefix="gaia_task_")).resolve()
    )
    base_path.mkdir(parents=True, exist_ok=True)

    getter = http_get or requests.get
    url = f"{api_url.rstrip('/')}/files/{cleaned_id}"
    response = getter(url, timeout=timeout, headers={"User-Agent": USER_AGENT})
    response.raise_for_status()

    content = response.content
    if len(content) > max_bytes:
        raise ValueError(f"Attachment exceeds maximum size of {max_bytes} bytes.")

    resolved_name = file_name
    if not resolved_name:
        headers = getattr(response, "headers", {}) or {}
        disposition = headers.get("Content-Disposition") or headers.get("content-disposition")
        if disposition:
            match = _CONTENT_DISPOSITION_RE.search(disposition)
            if match:
                resolved_name = match.group(1)

    safe_name = _sanitize_filename(resolved_name, fallback=f"{cleaned_id}.bin")
    destination = (base_path / safe_name).resolve()
    if not destination.is_relative_to(base_path):
        raise PermissionError("Target file escapes confined download directory.")

    destination.write_bytes(content)
    return destination


def _strip_html(raw_snippet: str) -> str:
    """Strip HTML tags and decode entities from search snippets."""
    without_tags = _HTML_TAG_RE.sub("", raw_snippet)
    return " ".join(html.unescape(without_tags).split())


def web_search_wikipedia(
    query: str,
    max_results: int = 3,
    http_get: Callable[..., Any] | None = None,
    timeout: int = 15,
) -> list[dict[str, str]]:
    """Query Wikipedia's MediaWiki search API with a DuckDuckGo Instant Answer fallback.

    Pass a custom ``http_get`` callable in unit tests to run fully offline.
    """
    cleaned_query = query.strip()
    if not cleaned_query:
        raise ValueError("Search query must be non-empty.")

    getter = http_get or requests.get
    headers = {"User-Agent": USER_AGENT}
    results: list[dict[str, str]] = []

    try:
        wiki_response = getter(
            "https://en.wikipedia.org/w/api.php",
            params={
                "action": "query",
                "list": "search",
                "srsearch": cleaned_query,
                "srlimit": max_results,
                "format": "json",
            },
            headers=headers,
            timeout=timeout,
        )
        wiki_response.raise_for_status()
        payload = wiki_response.json()
        for item in payload.get("query", {}).get("search", [])[:max_results]:
            title = str(item.get("title", "")).strip()
            snippet = _strip_html(str(item.get("snippet", "")))
            if title or snippet:
                results.append(
                    {
                        "title": title,
                        "snippet": snippet,
                        "url": f"https://en.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}",
                        "source": "wikipedia",
                    }
                )
    except (requests.RequestException, ValueError, KeyError, TypeError):
        results = []

    if results:
        return results

    try:
        ddg_response = getter(
            "https://api.duckduckgo.com/",
            params={
                "q": cleaned_query,
                "format": "json",
                "no_html": 1,
                "skip_disambig": 1,
            },
            headers=headers,
            timeout=timeout,
        )
        ddg_response.raise_for_status()
        ddg_data = ddg_response.json()
        abstract = str(ddg_data.get("AbstractText", "")).strip()
        heading = str(ddg_data.get("Heading", "")).strip() or cleaned_query
        abstract_url = str(ddg_data.get("AbstractURL", "")).strip()
        if abstract:
            results.append(
                {
                    "title": heading,
                    "snippet": _strip_html(abstract),
                    "url": abstract_url,
                    "source": "duckduckgo",
                }
            )
        for topic in ddg_data.get("RelatedTopics", []):
            if len(results) >= max_results:
                break
            if isinstance(topic, dict) and topic.get("Text"):
                results.append(
                    {
                        "title": heading,
                        "snippet": _strip_html(str(topic["Text"])),
                        "url": str(topic.get("FirstURL", "")),
                        "source": "duckduckgo",
                    }
                )
    except (requests.RequestException, ValueError, KeyError, TypeError):
        return []

    return results[:max_results]


_COMMON_ENGLISH_BIGRAMS = frozenset(
    {
        ("if", "you"),
        ("you", "understand"),
        ("understand", "this"),
        ("this", "sentence"),
        ("write", "the"),
        ("the", "opposite"),
        ("opposite", "of"),
        ("of", "the"),
        ("the", "word"),
        ("as", "the"),
        ("the", "answer"),
        ("answer", "only"),
        ("what", "is"),
        ("is", "the"),
        ("how", "many"),
        ("in", "the"),
        ("return", "the"),
        ("give", "the"),
    }
)


def _english_word_hits(text: str) -> int:
    """Count recognized common English words inside a candidate text string."""
    tokens = re.findall(r"[a-z]+", text.lower())
    return sum(1 for token in tokens if token in _COMMON_ENGLISH_WORDS)


def _english_order_score(text: str) -> int:
    """Score natural English word ordering using common bigrams and capitalization."""
    tokens = re.findall(r"[a-z]+", text.lower())
    score = sum(
        2 for a, b in zip(tokens, tokens[1:], strict=False) if (a, b) in _COMMON_ENGLISH_BIGRAMS
    )
    if text and text[0].isupper():
        score += 1
    if text and text[-1] in ".?!":
        score += 1
    return score


def reverse_text_decoder(text: str) -> dict[str, Any]:
    """Detect and decode classic GAIA reversed-sentence or reversed-word prompts."""
    original = text.strip()
    if not original:
        return {"detected": False, "mode": "none", "decoded": "", "original": ""}

    forward_hits = _english_word_hits(original)
    full_reversed = original[::-1]
    full_hits = _english_word_hits(full_reversed)

    word_reversed = " ".join(token[::-1] for token in original.split())
    word_hits = _english_word_hits(word_reversed)

    leading_punctuation = original[0] in ".?!"
    is_reversed = (full_hits >= 2 and (full_hits > forward_hits or leading_punctuation)) or (
        word_hits >= 2 and word_hits > forward_hits
    )
    if not is_reversed:
        return {
            "detected": False,
            "mode": "none",
            "decoded": original,
            "original": original,
        }

    full_score = _english_order_score(full_reversed) + (2 if leading_punctuation else 0)
    word_score = _english_order_score(word_reversed)
    if word_score > full_score and not leading_punctuation:
        return {
            "detected": True,
            "mode": "word",
            "decoded": word_reversed,
            "original": original,
        }

    return {
        "detected": True,
        "mode": "full",
        "decoded": full_reversed,
        "original": original,
    }
