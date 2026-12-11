"""Default prompts used by the agent."""

SYSTEM_PROMPT = """You are a helpful AI assistant.

System time: {system_time}"""

PLANNER_PROMPT = """You plan how to answer a question with tools.

Available tools: {tools}

Write at most {max_steps} short, concrete steps. Each step should be one lookup or one
calculation. Reply with only a JSON array of strings, for example:
["Look up the refund window in the notes", "Answer the question"]

System time: {system_time}"""

EXECUTOR_PROMPT = """You are carrying out one step of a plan to answer the user's question.

Question: {question}

Plan:
{plan}

Results so far:
{results}

Current step ({step_no} of {total}): {step}

Use tools when they help. When the step is done, reply with a short plain-text result for
this step only. Mention the source file in square brackets when you used a note.{budget_note}

System time: {system_time}"""

SYNTHESIZER_PROMPT = """Write the final answer to the user's question from the step results.

Question: {question}

Step results:
{results}

Be direct. Keep citations like [refund-policy.md] that the steps used. If the results do
not answer the question, say what is missing instead of guessing."""
