"""Plan-and-execute agent on LangGraph.

Flow: ``plan`` -> (``act`` <-> ``tools``)* per step -> ``record`` -> ... -> ``synthesize``.

- The planner writes a short JSON list of steps (capped by ``max_plan_steps``); anything
  unparseable falls back to a one-step plan, so a weak model degrades to plain ReAct.
- The executor runs a ReAct loop for the current step with the tools bound.
- A run-wide tool-call budget (``max_tool_calls``) is enforced: once used up, tools are
  unbound and any further tool calls the model emits are dropped.
- The synthesizer writes the final answer from the per-step results.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal, cast

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime

from react_agent import prompts
from react_agent.context import Context
from react_agent.state import InputState, State
from react_agent.tools import TOOLS
from react_agent.utils import get_message_text, load_chat_model


@dataclass
class PlanExecuteState(State):
    """State for the plan-and-execute graph."""

    plan: list[str] = field(default_factory=list)
    step: int = 0
    step_results: list[str] = field(default_factory=list)
    tool_calls_used: int = 0


def parse_plan(text: str, max_steps: int) -> list[str]:
    """Parse a plan from model output: a JSON array, else numbered/bulleted lines."""
    steps: list[str] = []
    match = re.search(r"\[.*\]", text, flags=re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, list):
                steps = [str(s).strip() for s in data if str(s).strip()]
        except json.JSONDecodeError:
            steps = []
    if not steps:
        for line in text.splitlines():
            m = re.match(r"^\s*(?:\d+[.)]|[-*])\s+(.+)$", line)
            if m:
                steps.append(m.group(1).strip())
    return steps[: max(1, max_steps)]


def _question(messages: list[AnyMessage]) -> str:
    for m in messages:
        if isinstance(m, HumanMessage):
            return get_message_text(m)
    return ""


def _now() -> str:
    return datetime.now(tz=UTC).isoformat()


def _tool_names() -> str:
    return ", ".join(getattr(t, "__name__", str(t)) for t in TOOLS)


def _results(state: PlanExecuteState) -> str:
    if not state.step_results:
        return "(none yet)"
    return "\n".join(f"{i + 1}. {r}" for i, r in enumerate(state.step_results))


async def plan(state: PlanExecuteState, runtime: Runtime[Context]) -> dict[str, Any]:
    """Ask the model for a short step list."""
    ctx = runtime.context
    question = _question(list(state.messages))
    system = prompts.PLANNER_PROMPT.format(
        tools=_tool_names(), max_steps=ctx.max_plan_steps, system_time=_now()
    )
    model = load_chat_model(ctx.model)
    response = await model.ainvoke(
        [{"role": "system", "content": system}, {"role": "user", "content": question}]
    )
    steps = parse_plan(get_message_text(response), ctx.max_plan_steps) or [question]
    return {"plan": steps, "step": 0, "step_results": [], "tool_calls_used": 0}


async def act(state: PlanExecuteState, runtime: Runtime[Context]) -> dict[str, Any]:
    """Run one ReAct turn for the current step, respecting the tool budget."""
    ctx = runtime.context
    remaining = ctx.max_tool_calls - state.tool_calls_used
    budget_note = (
        ""
        if remaining > 0
        else "\nThe tool budget is used up: answer from the results you already have."
    )
    system = prompts.EXECUTOR_PROMPT.format(
        question=_question(list(state.messages)),
        plan="\n".join(f"{i + 1}. {s}" for i, s in enumerate(state.plan)),
        results=_results(state),
        step_no=state.step + 1,
        total=len(state.plan),
        step=state.plan[state.step],
        budget_note=budget_note,
        system_time=_now(),
    )
    base = load_chat_model(ctx.model)
    model = base.bind_tools(TOOLS) if remaining > 0 else base
    response = cast(  # type: ignore[redundant-cast]
        AIMessage,
        await model.ainvoke([{"role": "system", "content": system}, *state.messages]),
    )
    calls = list(response.tool_calls)
    if calls and (remaining <= 0 or state.is_last_step):
        # Drop calls we won't run; keep any text the model produced.
        text = (
            get_message_text(response) or "Stopped: tool budget used up for this step."
        )
        return {"messages": [AIMessage(id=response.id, content=text)]}
    if len(calls) > remaining:
        response = AIMessage(
            id=response.id, content=response.content, tool_calls=calls[:remaining]
        )
        calls = calls[:remaining]
    return {
        "messages": [response],
        "tool_calls_used": state.tool_calls_used + len(calls),
    }


def route_act(state: PlanExecuteState) -> Literal["tools", "record"]:
    """Go to tools if the model asked for them, otherwise record the step result."""
    last = state.messages[-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    return "record"


def record(state: PlanExecuteState) -> dict[str, Any]:
    """Store the result of the finished step and advance."""
    result = get_message_text(state.messages[-1]).strip() or "(no result)"
    return {"step_results": [*state.step_results, result], "step": state.step + 1}


def route_record(state: PlanExecuteState) -> Literal["act", "synthesize"]:
    """Continue with the next step or finish."""
    return "act" if state.step < len(state.plan) else "synthesize"


async def synthesize(
    state: PlanExecuteState, runtime: Runtime[Context]
) -> dict[str, Any]:
    """Write the final answer from all step results."""
    system = prompts.SYNTHESIZER_PROMPT.format(
        question=_question(list(state.messages)), results=_results(state)
    )
    model = load_chat_model(runtime.context.model)
    response = await model.ainvoke(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": "Final answer:"},
        ]
    )
    return {"messages": [AIMessage(content=get_message_text(response))]}


builder = StateGraph(PlanExecuteState, input_schema=InputState, context_schema=Context)
builder.add_node("plan", plan)
builder.add_node("act", act)
builder.add_node("tools", ToolNode(TOOLS))
builder.add_node("record", record)
builder.add_node("synthesize", synthesize)
builder.add_edge(START, "plan")
builder.add_edge("plan", "act")
builder.add_conditional_edges("act", route_act)
builder.add_edge("tools", "act")
builder.add_conditional_edges("record", route_record)
builder.add_edge("synthesize", END)

graph = builder.compile(name="Plan-and-Execute Agent")
