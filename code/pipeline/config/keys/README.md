# API keys

One slot per harness under `pipeline/`:

```text
config/keys/pipeline/
├── dsh/deepseek-flash.env.example
├── claude/claude-opus-5-5.env.example
└── codex/openai__gpt-6.1-sol.env.example
```

## Setup

```bash
cp code/pipeline/config/keys/pipeline/dsh/deepseek-flash.env.example \
   code/pipeline/config/keys/pipeline/dsh/deepseek-flash.env
# edit: DEEPSEEK_API_KEY=...
```

Same for `claude/` and `codex/`. Model id `/` → `__` in the filename.

| Harness | Example model | Key variable |
| --- | --- | --- |
| `dsh` | `deepseek-flash` | `DEEPSEEK_API_KEY` |
| `claude` | `claude-opus-5-5` | `OPENROUTER_API_KEY` / `ANTHROPIC_AUTH_TOKEN` |
| `codex` | `openai/gpt-6.1-sol` | `OPENROUTER_API_KEY` |

**Never commit filled `.env` files** — only `*.env.example` ship.
