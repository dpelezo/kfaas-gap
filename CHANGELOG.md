# Changelog

## 0.1.0 (2026-12-23)

The first release: an early preview.

### Added

- **An MCP server** (`kfaas-gap mcp`), so Claude Code or another assistant can find why an agent gets answers wrong. Three tools: find the wrong answers, get the evidence for one, make the report. It needs no model key, because the assistant does the reading.
- **The report** (`kfaas-gap report`), from a LangSmith or Langfuse project or an export: each wrong answer's likely cause, what the agent said, and whether its model was given the text. A docs folder is optional. This one uses a model, on your key.
- **A sample report** (`kfaas-gap sample`), with no key and no network.

### Measured

- Through the MCP server, 15 of 15 planted failures (95% CI 80% to 100%) with Claude Haiku as the assistant. With the `report` command, 14 of 15 (70% to 99%) on an earlier version of the same test.
- On a benchmark, an earlier detector was right for 81 of 140 failures (58%; 50% to 66%).

### Known limits

- Langfuse is in early testing, and Cursor hasn't been tried.
- It's for agents that answer from documents, not for agents that only call tools.

### Installing

```bash
claude mcp add kfaas-gap -- uvx "kfaas-gap[mcp]" mcp
```

If you added it from GitHub before this release, run `claude mcp remove kfaas-gap` first.
