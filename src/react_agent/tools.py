"""Tools available to the agents.

- ``calculator``: safe arithmetic on an AST whitelist, no ``eval``.
- ``search_notes``: BM25 search over a local folder of Markdown/text notes; results cite
  the file name so answers can point to their source.
- ``search``: Tavily web search from the upstream template. It is only registered when
  ``TAVILY_API_KEY`` is set, so the agents run fully offline otherwise.
"""

from __future__ import annotations

import ast
import math
import operator
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, List, cast

from langgraph.runtime import get_runtime

from react_agent.context import Context

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_FUNCS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "round": round,
    "abs": abs,
    "min": min,
    "max": max,
    "log": math.log,
}
_MAX_EXPONENT = 100


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError("exponent too large")
        return cast(float, _BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return cast(float, _UNARY_OPS[type(node.op)](_eval_node(node.operand)))
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _FUNCS
        and not node.keywords
    ):
        return cast(float, _FUNCS[node.func.id](*[_eval_node(a) for a in node.args]))
    raise ValueError(f"unsupported expression: {ast.dump(node)[:60]}")


def evaluate(expression: str) -> float:
    """Evaluate an arithmetic expression safely."""
    if len(expression) > 200:
        raise ValueError("expression too long")
    return _eval_node(ast.parse(expression.replace("^", "**"), mode="eval"))


def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. "12 * 5 * 0.85" or "sqrt(2) + 1".

    Supports + - * / // % ** and sqrt, round, abs, min, max, log. Use this instead of
    doing arithmetic in your head.
    """
    try:
        value = evaluate(expression)
    except (
        ValueError,
        SyntaxError,
        ZeroDivisionError,
        OverflowError,
        TypeError,
    ) as exc:
        return f"Error: could not evaluate {expression!r}: {exc}"
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return f"{expression} = {value}"


_STOPWORDS = frozenset(
    "a an and are as at be by can do does for from how i in is it of on or the to "
    "what when which who why with".split()
)


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOPWORDS]


@lru_cache(maxsize=8)
def _load_notes(notes_dir: str) -> tuple[tuple[str, str], ...]:
    root = Path(notes_dir)
    if not root.is_dir():
        return ()
    out = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() in {".md", ".txt"} and path.name.lower() != "readme.md":
            for para in re.split(r"\n\s*\n", path.read_text(encoding="utf-8")):
                if para.strip():
                    out.append((str(path.relative_to(root)), para.strip()))
    return tuple(out)


def rank_notes(
    query: str, notes: tuple[tuple[str, str], ...], k: int
) -> list[tuple[str, str]]:
    """Rank (source, passage) pairs for a query with BM25."""
    docs = [Counter(_tokens(f"{src} {txt}")) for src, txt in notes]
    if not docs:
        return []
    avg = sum(sum(d.values()) for d in docs) / len(docs)
    terms = set(_tokens(query))
    scores = []
    for i, d in enumerate(docs):
        length = sum(d.values())
        s = 0.0
        for t in terms:
            if d[t]:
                df = sum(1 for x in docs if x[t])
                idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
                s += idf * d[t] * 2.2 / (d[t] + 1.2 * (0.25 + 0.75 * length / avg))
        if s > 0:
            scores.append((s, i))
    scores.sort(key=lambda x: (-x[0], x[1]))
    return [notes[i] for _, i in scores[:k]]


def search_notes(query: str) -> str:
    """Search the local notes for passages relevant to the query.

    Returns up to a few passages, each prefixed with its source file. Cite the source
    file name when you use a passage.
    """
    ctx = get_runtime(Context).context
    hits = rank_notes(query, _load_notes(ctx.notes_dir), ctx.max_search_results)
    if not hits:
        return f"No notes matched {query!r}."
    return "\n\n".join(f"[{src}] {txt}" for src, txt in hits)


async def search(query: str) -> dict[str, Any] | None:
    """Search for general web results.

    This function performs a search using the Tavily search engine, which is designed
    to provide comprehensive, accurate, and trusted results. It's particularly useful
    for answering questions about current events.
    """
    from langchain_tavily import TavilySearch

    runtime = get_runtime(Context)
    wrapped = TavilySearch(max_results=runtime.context.max_search_results)
    return cast(dict[str, Any], await wrapped.ainvoke({"query": query}))


def get_tools() -> List[Callable[..., Any]]:
    """Return the tools to register; web search only when a Tavily key is present."""
    tools: List[Callable[..., Any]] = [calculator, search_notes]
    if os.environ.get("TAVILY_API_KEY"):
        tools.append(search)
    return tools


TOOLS: List[Callable[..., Any]] = get_tools()
