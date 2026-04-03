# Minimal codex in Go

![Run Screenshot](./run.png)

This project is a minimal Go recreation of a `Codex`-style local coding agent.

It includes:

- a terminal UI inspired by Codex-style layouts
- a small query engine
- an OpenAI Responses API backed worker agent with function calling
- a lightweight leader/planner/worker coordinator
- safer local tools: `shell`, `listfiles`, `readfile`, `searchtext`, `writefile`
- slash commands and in-app model switching

## Run

```bash
export OPENAI_API_KEY=your_key
export OPENAI_MODEL=gpt-4.1-mini
go run .
```

## Example commands

```text
inspect the current directory and summarize the project
read go.mod and explain the module
create notes.txt with a short summary of this repo
team: inspect the current directory, identify main packages, and summarize responsibilities
/tools
/model
/model gpt-5.4-mini
```

## Notes

This is intentionally minimal:

- the worker is powered by a real LLM API
- tool calling uses OpenAI function calling over the Responses API
- multi-agent support is a small planner plus concurrent workers
- shell is available, but dangerous `rm` commands require explicit `/approve`
- the UI is intentionally similar in terminal layout, not a byte-for-byte clone of Codex

The point is to reproduce the shape of Claude Code, not its full capability.

