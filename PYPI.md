# kfaas-gap

**Find out why your AI agent gets answers wrong, from the traces it already logs.**

For agents that answer from documents and log to LangSmith or Langfuse. It sorts each wrong answer into its likely cause, and each cause has a different fix:

| Cause | What to fix |
| --- | --- |
| Search missed it | The search. More docs won't help. |
| The model never saw it | The code that passes search results on |
| The model saw it and didn't use it | The prompt or the model |
| It isn't in anything found | Write it down |

## Use it from Claude Code

With [uv](https://docs.astral.sh/uv/) installed, in the terminal where `LANGSMITH_API_KEY` is set:

```bash
claude mcp add kfaas-gap -- uvx "kfaas-gap[mcp]" mcp
```

Start `claude` and ask: *"Why is my agent getting answers wrong? Use kfaas-gap on the LangSmith project my-agent."* It needs no model key: your assistant does the reading. To try it with no key at all, ask it to use the sample.

[Cursor and Langfuse setup, and the command-line report](https://github.com/dpelezo/kfaas-gap#mcp)

## See a sample report first

```bash
uvx kfaas-gap sample
```

No key, no network. It saves a page you can open in your browser.

## What to know before you rely on it

- **We planted 15 failures in an agent, and it named the right cause for all 15,** with Claude Haiku as the assistant (95% CI 80% to 100%). [Repeat the test](https://github.com/dpelezo/kfaas-gap/tree/main/examples/broken-agent).
- **Real failures are harder.** On a benchmark, an earlier detector was right for 81 of 140 (58%; 95% CI 50% to 66%). Treat each cause as likely, not certain. [Every result, misses included](https://github.com/dpelezo/kfaas-gap/blob/main/bench/results/README.md).
- **Where your data goes:** it runs on your computer and only reads your traces. Their text goes to your assistant, and so to its model provider.
- **It's an early preview.** LangSmith works today, and Langfuse is in early testing.

Apache 2.0. Questions and bugs: [GitHub issues](https://github.com/dpelezo/kfaas-gap/issues).
