# Autonomous Agent Design

Homework on LLM agents: LangGraph, LangChain, RAG, tools. Each `HM*` folder is a separate homework with
its own code, tests and `README.md`. Change only the `HM*` the task is about.

The task text comes in the session. `README.md` is written at the end, when I ask, to match the final code;
until then it may be outdated.

All `HM*` go to one GitHub repository. `.venv`, `.env`, `.env.example`, `requirements.txt`, `.gitignore`
and `.vscode/` are shared and live only in this folder, never inside an `HM*`. For a new `HM*`, add it to
the `homework` list in `.vscode/launch.json` and point `python.testing.cwd` and
`python.analysis.extraPaths` in `.vscode/settings.json` at it. With a
`langgraph.json`, add a Studio configuration too.

## Environment

- Windows, Python 3.13. Installing a package affects every `HM*`, because the venv is shared.
- Call Python by path, from the `HM*` folder: `../.venv/Scripts/python.exe`. A bare `python` may be the
  Microsoft Store stub.
- Packages: `uv pip install --python ../.venv/Scripts/python.exe <name>`, and add the package to
  the shared `requirements.txt`. The venv has no `pip`.

## Running

- Tests, Bash, from the `HM*` folder: `LANGSMITH_TRACING=false ../.venv/Scripts/python.exe -m pytest -q`. Without the variable
  the tests send traces to LangSmith, because `.env` turns tracing on.
- Ask before running `main.py` or anything else that calls a real model: it spends OpenRouter tokens.
- `.env` is denied for reading. Take variable names from `.env.example`.

## Code

- A requested code change needs no confirmation; keep the diff minimal.
- Ask before deleting, moving or renaming files, removing unrelated code, `git commit` or `git push`.
- LangGraph and LangChain APIs change between versions. Check the signature in the installed package
  under `.venv`, not from memory.
- Do not create files I did not ask for (notebooks, demos, extra docs). If one seems needed, ask first
  and say what it is for.
- Stage named files only, and only when asked.

`~/.claude/hooks/ruff-check.mjs` runs `ruff` on every edited `.py` file and returns errors to you.

Pyright reports type errors on working LangGraph idioms (`Literal['tools', END]`, a plain dict as
`config`, `messages[-1].tool_calls`). Do not rewrite code for these; fix only errors your edit introduced.

## Explaining

I know Node.js and TypeScript well; Python, LangGraph and Jupyter are new to me. For these topics this
overrides the "no simplification" rule of the Senior Dev style:

- Explain a new term in one sentence when it first appears, with the closest Node/TS analogy if there is
  a real one.
- "How do I run or debug this" gets the exact command or button, then what I will see on the screen.
- When I ask about a file, say first who created it (me, you, or a tool) and whether it updates itself.
- If an answer contradicts an earlier one, say which of the two is wrong.
