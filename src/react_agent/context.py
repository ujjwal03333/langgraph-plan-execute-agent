"""Define the configurable parameters for the agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Annotated

from . import prompts


@dataclass(kw_only=True)
class Context:
    """The context for the agent."""

    system_prompt: str = field(
        default=prompts.SYSTEM_PROMPT,
        metadata={
            "description": "The system prompt to use for the agent's interactions. "
            "This prompt sets the context and behavior for the agent."
        },
    )

    model: Annotated[str, {"__template_metadata__": {"kind": "llm"}}] = field(
        default="anthropic/claude-sonnet-4-5-20250929",
        metadata={
            "description": "The name of the language model to use for the agent's main interactions. "
            "Should be in the form: provider/model-name."
        },
    )

    max_search_results: int = field(
        default=10,
        metadata={
            "description": "The maximum number of search results to return for each search query."
        },
    )

    notes_dir: str = field(
        default=str(Path(__file__).parent / "notes"),
        metadata={
            "description": "Folder of Markdown/text notes searched by search_notes."
        },
    )

    max_plan_steps: int = field(
        default=4,
        metadata={"description": "Upper bound on steps the planner may produce."},
    )

    max_tool_calls: int = field(
        default=8,
        metadata={
            "description": "Tool-call budget for one plan-and-execute run. When it is used "
            "up, the executor must answer from what it already has."
        },
    )

    def __post_init__(self) -> None:
        """Fetch env vars for attributes that were not passed as args."""
        for f in fields(self):
            if not f.init:
                continue

            if getattr(self, f.name) == f.default:
                value = os.environ.get(f.name.upper(), f.default)
                if isinstance(f.default, int) and isinstance(value, str):
                    value = int(value)
                setattr(self, f.name, value)
