# Pure-prompt task (isolated)

Agent sees only `video.mp4` + filled prompt. **No** pipeline observation tools on PATH.

Setup / run order: [`../../AGENTS.md`](../../AGENTS.md) §6.

**Flow:** agent always edits **`work.blend`**; may copy/overwrite **`scene.blend`** anytime → **agent done = non-empty `log.md` + `scene.blend` + exit** → harness post-render → `whitemodel.mp4` (separate `product_status`, not part of agent `status`).  
`--limit` stops the **agent only**. Timeout with only `work.blend` → salvage + `blend_source=work.blend_salvaged`. No `log.md` → `incomplete_no_log`.

### Timing (only three numbers that matter)

| field | meaning |
|-------|---------|
| **`agent`** / `agent_s` | agent wall time inside `--limit` (previews included; full-timeline final encode leaks deducted) |
| **`render_final`** / `render_final_s` | harness encode time (not part of agent done criteria) |
| **`total`** / `wall_s` | `agent + render_final` |

```bash
source code/pipeline/env.sh
$WB_PYTHON code/just_agent/run_one.py --case R237 --harness dsh --gpu 0
$WB_PYTHON code/just_agent/run_batch.py --harness dsh --gpus 0,1,2,3
```

Prompts: `prompts/whitemodel.txt` / `whitemodel_zh.txt`.  
Keys: `code/pipeline/config/keys/pure/<harness>/<model>.env` (smoke: `_test/…`).
