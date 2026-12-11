# Attribution

This repository adapts **langchain-ai/react-agent**.

- Upstream: https://github.com/langchain-ai/react-agent
- License: MIT, Copyright (c) 2024 LangChain (see `LICENSE`, unchanged)
- Base commit: `14c6f7d` (2026-12-10). The full upstream history is preserved.

## Upstream work (not mine)
Everything at the base commit: the ReAct graph (`graph.py`), `State`/`InputState`, `Context` and its env loading, `load_chat_model`, the Tavily `search` tool, the LangGraph Studio config, the tests, CI and the original README.

## My changes (Ujjwal Singh, @ujjwal03333)
All commits after `14c6f7d`:
- New: `src/react_agent/plan_execute.py` (plan-and-execute graph), `src/react_agent/notes/` (made-up sample notes), `tests/unit_tests/fakes.py`, `test_tools.py`, `test_plan_execute.py`, `tests/__init__.py`
- Modified:
  - `tools.py`: added `calculator` and `search_notes`. Tavily `search` is now registered only when `TAVILY_API_KEY` is set, and its import is lazy.
  - `context.py`: added `notes_dir`, `max_plan_steps` and `max_tool_calls`; integer env vars are converted to int.
  - `prompts.py`: added planner, executor and synthesizer prompts.
  - `langgraph.json`: registered the `plan_execute` graph.
  - `.env.example`: documented the optional settings.
  - `pyproject.toml`: project name, description and author list (upstream author kept); `Makefile` trimmed to targets that work here.
  - CI: fixed the codespell step, made the integration-test workflow manual-only (it needs real API keys) and removed the upstream Dependabot config.
- Docs: new `README.md`, `ATTRIBUTION.md`, `CHANGELOG.md`; the upstream README moved unedited to `UPSTREAM_README.md`

Work on these changes was done with help from an AI coding assistant; the tests run without network access.
