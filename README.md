# Minimal codex in Go

![Run Screenshot](./run.png)

This project is a minimal Go recreation of a `Codex`-style local coding agent.

It includes:

- a terminal UI inspired by Codex-style layouts
- a small query engine
- an OpenAI Responses API backed worker agent with function calling
- a lightweight leader/planner/worker coordinator
- automatic multi-step planning for larger tasks
- step-by-step process output shown in the UI
- step retries with visible failure messages, up to 5 attempts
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
plan: build a feature to add retries and user-visible progress
team: inspect the current directory, identify main packages, and summarize responsibilities
/tools
/model
/model gpt-5.4-mini
```

## Notes

This is intentionally minimal:

- the worker is powered by a real LLM API
- tool calling uses OpenAI function calling over the Responses API
- task execution now defaults to an execution plan, so larger requests can be handled across multiple model calls
- the UI renders the final answer together with the execution process and retry/failure details
- step execution retries transient failures up to 5 times before surfacing the error
- shell is available, but dangerous `rm` commands require explicit `/approve`
- the UI is intentionally similar in terminal layout, not a byte-for-byte clone of Codex

The point is to reproduce the shape of Claude Code, not its full capability.
