# MAVE Code

```text
code/
├── pipeline/     # Metric Observation → Agentic Modeling → Verification
├── just_agent/   # Pure-prompt baseline (video + prompt only)
└── eval/         # MAVEBench scoring (independent of the runner)
```

| Path | Role |
| --- | --- |
| [`pipeline/`](./pipeline) | Full MAVE inference stack |
| [`just_agent/`](./just_agent) | Isolated pure-prompt agent |
| [`eval/`](./eval) | Score `scene.blend` on MAVEBench |

**Deploy & run (for agents and humans):** [`../AGENTS.md`](../AGENTS.md)

Quick start: [`pipeline/README.md`](./pipeline/README.md) · Evaluation: [`eval/README.md`](./eval/README.md).
