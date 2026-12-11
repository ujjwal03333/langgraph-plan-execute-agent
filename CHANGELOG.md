# Changelog

Changes on top of upstream `langchain-ai/react-agent` at `14c6f7d`.

## [0.1.1] - 2026-12-12
### Changed
- Fixed the failing codespell CI step.
- Integration tests (real model, API keys) now run manually only; removed the upstream Dependabot config.
- Project metadata names this repo; Makefile trimmed to working targets; `.env.example` cleaned up; README installs `langgraph-cli`.

## [0.1.0] - 2026-12-12
### Added
- `plan_execute` graph: plan → per-step ReAct with tools → record → synthesize, with a run-wide tool-call budget and plan-parsing fallbacks.
- `calculator` (AST-whitelisted) and `search_notes` (BM25 over local notes, cited by file) tools, plus bundled sample notes.
- `Context.notes_dir`, `max_plan_steps` and `max_tool_calls`.
- 16 new offline unit tests with a scripted fake chat model (19 unit tests in total).

### Changed
- Tavily web search is registered only when `TAVILY_API_KEY` is set, so the agents run offline by default.
- The upstream README moved to `UPSTREAM_README.md`.
