import importlib

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from react_agent import plan_execute
from react_agent.context import Context
from tests.unit_tests.fakes import ScriptedChatModel, tool_call

react_graph_module = importlib.import_module("react_agent.graph")

pytestmark = pytest.mark.anyio

QUESTION = "How much do 5 Team seats cost per month with the annual discount?"


def use_model(
    monkeypatch: pytest.MonkeyPatch, module: object, model: ScriptedChatModel
) -> None:
    monkeypatch.setattr(module, "load_chat_model", lambda _name: model)


def test_parse_plan_variants() -> None:
    assert plan_execute.parse_plan('Sure:\n["a", "b"]', 4) == ["a", "b"]
    assert plan_execute.parse_plan("1. look up\n2) compute\n- answer", 4) == [
        "look up",
        "compute",
        "answer",
    ]
    assert plan_execute.parse_plan('["a","b","c","d","e"]', 2) == ["a", "b"]
    assert plan_execute.parse_plan("no plan here", 3) == []


async def test_plan_execute_runs_tools_per_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ScriptedChatModel(
        responses=[
            AIMessage(
                content='["Find the Team plan price and discount", "Compute 5 seats"]'
            ),
            tool_call("search_notes", "c1", query="Team plan price annual discount"),
            AIMessage(
                content="Team is 20 USD/seat/month; annual gives 15% off [pricing.md]."
            ),
            tool_call("calculator", "c2", expression="5 * 20 * 0.85"),
            AIMessage(content="5 seats cost 85 USD per month."),
            AIMessage(content="About 85 USD per month for 5 Team seats [pricing.md]."),
        ]
    )
    use_model(monkeypatch, plan_execute, model)
    out = await plan_execute.graph.ainvoke(
        {"messages": [("user", QUESTION)]}, context=Context(model="fake/scripted")
    )

    assert out["plan"] == ["Find the Team plan price and discount", "Compute 5 seats"]
    assert out["tool_calls_used"] == 2
    assert out["step_results"] == [
        "Team is 20 USD/seat/month; annual gives 15% off [pricing.md].",
        "5 seats cost 85 USD per month.",
    ]
    tool_outputs = [m.content for m in out["messages"] if isinstance(m, ToolMessage)]
    assert "[pricing.md]" in tool_outputs[0] and "20 USD per seat" in tool_outputs[0]
    assert tool_outputs[1] == "5 * 20 * 0.85 = 85"
    assert out["messages"][-1].content.startswith("About 85 USD")
    assert model.responses == []
    # The executor prompt for step 2 carried step 1's result.
    step2_system = model.calls[3][0].content
    assert "Current step (2 of 2): Compute 5 seats" in step2_system
    assert "1. Team is 20 USD/seat/month" in step2_system


async def test_tool_budget_is_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    model = ScriptedChatModel(
        responses=[
            AIMessage(content='["Look things up"]'),
            tool_call("search_notes", "c1", query="refund"),
            tool_call(
                "search_notes", "c2", query="refund again"
            ),  # over budget: dropped
            AIMessage(content="Refunds within 30 days [refund-policy.md]."),
        ]
    )
    use_model(monkeypatch, plan_execute, model)
    out = await plan_execute.graph.ainvoke(
        {"messages": [("user", "What is the refund window?")]},
        context=Context(model="fake/scripted", max_tool_calls=1),
    )
    assert sum(isinstance(m, ToolMessage) for m in out["messages"]) == 1
    assert out["tool_calls_used"] == 1
    assert out["step_results"] == ["Stopped: tool budget used up for this step."]
    # After the budget ran out, the synthesizer prompt told the model what happened.
    assert "budget used up" in model.calls[-1][0].content
    assert out["messages"][-1].content == "Refunds within 30 days [refund-policy.md]."


async def test_unparseable_plan_falls_back_to_single_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ScriptedChatModel(
        responses=[
            AIMessage(content="I will just answer."),
            AIMessage(content="Support runs 09:00-18:00 IST on weekdays."),
            AIMessage(content="Weekdays, 09:00-18:00 IST."),
        ]
    )
    use_model(monkeypatch, plan_execute, model)
    out = await plan_execute.graph.ainvoke(
        {"messages": [("user", "When is support open?")]},
        context=Context(model="fake/scripted"),
    )
    assert out["plan"] == ["When is support open?"]
    assert out["messages"][-1].content == "Weekdays, 09:00-18:00 IST."


async def test_upstream_react_graph_works_offline_with_new_tools(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = ScriptedChatModel(
        responses=[
            tool_call("calculator", "c1", expression="30 * 3"),
            AIMessage(content="90"),
        ]
    )
    use_model(monkeypatch, react_graph_module, model)
    out = await react_graph_module.graph.ainvoke(
        {"messages": [("user", "30 times 3?")]}, context=Context(model="fake/scripted")
    )
    assert out["messages"][-2].content == "30 * 3 = 90"
    assert out["messages"][-1].content == "90"
