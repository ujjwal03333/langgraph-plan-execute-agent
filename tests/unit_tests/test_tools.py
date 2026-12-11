import pytest

from react_agent import tools
from react_agent.context import Context


def test_calculator_arithmetic_and_functions() -> None:
    assert tools.calculator("12 * 5 * 0.85") == "12 * 5 * 0.85 = 51"
    assert tools.calculator("2^10") == "2^10 = 1024"
    assert tools.calculator("round(sqrt(2), 3)") == "round(sqrt(2), 3) = 1.414"
    assert tools.calculator("-(3 + 4) // 2") == "-(3 + 4) // 2 = -4"


@pytest.mark.parametrize(
    "expr",
    [
        "__import__('os').system('id')",
        "open('x')",
        "(1).real",
        "1/0",
        "9**9999",
        "x + 1",
        "1 +",
    ],
)
def test_calculator_rejects_unsafe_or_invalid(expr: str) -> None:
    assert tools.calculator(expr).startswith("Error:")


def test_rank_notes_finds_the_right_file() -> None:
    notes = tools._load_notes(Context().notes_dir)
    sources = {src for src, _ in notes}
    assert sources == {"pricing.md", "refund-policy.md", "support-hours.md"}
    assert tools.rank_notes("refund window days", notes, 1)[0][0] == "refund-policy.md"
    assert tools.rank_notes("team plan price per seat", notes, 1)[0][0] == "pricing.md"
    assert tools.rank_notes("zebra", notes, 3) == []


def test_web_search_only_with_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    assert [t.__name__ for t in tools.get_tools()] == ["calculator", "search_notes"]
    monkeypatch.setenv("TAVILY_API_KEY", "test-placeholder")
    assert "search" in [t.__name__ for t in tools.get_tools()]


def test_context_reads_int_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MAX_TOOL_CALLS", "3")
    assert Context().max_tool_calls == 3
