# langgraph-plan-execute-agent

A plan-and-execute agent on LangGraph. It writes a short plan, then works through each step with tools (a safe calculator and BM25 search over your Markdown notes), and writes a final answer from the step results with source citations. A run-wide tool-call budget stops it from looping. Every test runs offline against a scripted fake chat model.

> **Built on [langchain-ai/react-agent](https://github.com/langchain-ai/react-agent)** (MIT, © 2024 LangChain). The ReAct graph, context and state classes, model loading, LangGraph Studio setup and CI are upstream work. My changes are below and in [CHANGELOG.md](CHANGELOG.md); see [ATTRIBUTION.md](ATTRIBUTION.md). The original README is kept as [UPSTREAM_README.md](UPSTREAM_README.md).

## Graph

```mermaid
graph TD
  start([start]) --> plan
  plan --> act
  act -. tool calls .-> tools
  tools --> act
  act -. step done .-> record
  record -. more steps .-> act
  record -. last step .-> synthesize
  synthesize --> finish([end])
```

- **plan** asks the model for a JSON list of at most `max_plan_steps` steps. If the reply isn't parseable, it tries numbered or bulleted lines, then falls back to a one-step plan (the question itself), so a weak model degrades to plain ReAct instead of failing.
- **act** runs a ReAct turn for the current step. The system prompt carries the plan, the earlier step results and the current step.
- **tools** is LangGraph's `ToolNode`.
- **record** stores the step's result and moves to the next step.
- **synthesize** writes the final answer from the step results, keeping citations such as `[pricing.md]`.
- **Tool budget:** `max_tool_calls` is counted across the whole run. When it runs out, tools are unbound, extra tool calls are dropped, and the prompt tells the model to answer from what it has.

Both graphs are registered in `langgraph.json`: `agent` (upstream ReAct) and `plan_execute` (new).

## Tools

| Tool | Notes |
|---|---|
| `calculator` | Evaluates an AST against a whitelist (+ − × ÷, //, %, **, sqrt, round, abs, min, max, log). No `eval`, and exponents and length are capped |
| `search_notes` | BM25 over paragraphs of `.md`/`.txt` files in `NOTES_DIR`. Results are prefixed with the source file. A few sample notes are bundled in `src/react_agent/notes/` |
| `search` | Upstream Tavily web search, registered only when `TAVILY_API_KEY` is set |

## Run

```bash
uv venv && uv pip install -e . "langgraph-cli[inmem]" pytest anyio ruff mypy
cp .env.example .env            # add a model key, e.g. ANTHROPIC_API_KEY or OPENAI_API_KEY
langgraph dev                   # LangGraph Studio; pick the "plan_execute" graph
```

Settings come from `Context` or environment variables: `MODEL` (`provider/model`), `NOTES_DIR`, `MAX_PLAN_STEPS` (4), `MAX_TOOL_CALLS` (8) and `MAX_SEARCH_RESULTS`.

## Tests

```bash
pytest tests/unit_tests     # offline
ruff check . && ruff format --check . && mypy --strict src
```

`tests/unit_tests/fakes.py` has a `ScriptedChatModel` that returns pre-written messages, including tool calls, and records every prompt. The tests run the real compiled graphs with real tools and check:
- the plan is parsed
- tools run per step and their real output reaches the model
- step 2's prompt includes step 1's result
- the budget drops over-limit calls
- an unparsable plan falls back to one step
- the upstream ReAct graph still works offline with the new tools
- the calculator rejects unsafe input

The upstream integration test (`tests/integration_tests`) calls a real model and needs API keys, so I didn't run it.

## Limits

- I haven't measured answer quality with a real model; the tests check control flow and tool wiring, not how good the answers are.
- There's no replanning. If a step fails, later steps still run, and the synthesizer is told to say what's missing.
- Note search is lexical and runs over the bundled sample notes unless you set `NOTES_DIR`.

## License

MIT, same as upstream; the upstream copyright notice is kept in [LICENSE](LICENSE).
