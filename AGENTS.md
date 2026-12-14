# AGENTS.md — deploy & run MAVE

Instructions for coding agents (and humans) to set up this repo and launch the stack.
Prefer this file over scattering absolute paths into source.

## Repo map

```text
MAVE/
├── code/
│   ├── pipeline/     # full stack: observe → agent → verify
│   ├── just_agent/   # pure-prompt baseline (video + prompt only; no pipeline tools)
│   └── eval/         # MAVEBench scoring (Blender)
├── dataset/prepare_data/   # smoke-ready Metric Observation packs (if shipped)
├── benchmark/        # MAVEBench layout (download from HF)
├── outputs/          # local runs (gitignored)
└── AGENTS.md         # this file
```

| Goal | Entry |
| --- | --- |
| Full MAVE (observation + agent) | `code/pipeline/` |
| Pure-prompt agent only | `code/just_agent/` |
| Score `scene.blend` | `code/eval/` |

Detail docs: [`code/pipeline/README.md`](./code/pipeline/README.md) · [`code/eval/README.md`](./code/eval/README.md) · [`code/just_agent/README.md`](./code/just_agent/README.md).

## Prerequisites

| Dependency | Notes |
| --- | --- |
| GPU + CUDA driver | Perception + Cycles |
| Python 3.10+ env | Install `code/pipeline/requirements.txt` (numpy, torch, transformers, …) |
| **Blender 4.5.x LTS** | On `PATH` or set `BLENDER=` (eval tested with **4.5.14**) |
| `ffmpeg` | On `PATH` or set `FFMPEG=` |
| LLM harness CLI | At least one of: `dsh`, `claude`, `codex` (see harness below) |
| Perception weights | Local checkpoints; paths via `env.sh` (see below) |

Do **not** hard-code `/home/...` user paths into tracked source. Use `env.sh` / `paths.yaml` / environment variables.

## 1) Machine config (required once)

From repo root:

```bash
cp code/pipeline/env.sh.example code/pipeline/env.sh
cp code/pipeline/shared/paths.yaml.example code/pipeline/shared/paths.yaml
```

Edit both files for **this machine**:

### `env.sh`

- Set `MAVE_HOME` (or edit `U=`) to your home / data root.
- Point `WB_ENV` / `WB_PYTHON` at the whitebox conda/venv.
- Point `BLENDER` at Blender 4.5.
- Point every `*_MODEL` / `*_SRC` / `*_CKPT` at downloaded weights (DA3, PI3, SAM3, SAM-3D-Body, DETR, DINOv2, ViTPose, Mask2Former, …).
- Optional: `HF_HOME`, `TORCH_HOME`, CUDA/OptiX cache dirs.

Then:

```bash
source code/pipeline/env.sh
# sanity
command -v "$WB_PYTHON"
command -v blender || command -v "$BLENDER"
"$WB_PYTHON" -c "import torch,cv2,yaml; print('ok', torch.__version__)"
```

`env.sh` and `paths.yaml` are **gitignored**. Ship only the `*.example` files.

### `paths.yaml`

Fill absolute paths (see comments in the example):

| Key | Meaning |
| --- | --- |
| `root` | `…/MAVE/code/pipeline` |
| `wb_python` | same as `$WB_PYTHON` |
| `blender_real` | real Blender binary (wrap uses this) |
| `dsh_bin` | `dsh` binary (only if `--harness dsh`) |
| `data_gt50` | prepared observation root (`data_ready.json` + `agent/`) |
| `videos_json` | optional; required for `just_agent` unless `--videos-json` |
| `out_root` / `out_root_dev` | run outputs |
| `keys_root` | `…/MAVE/code/pipeline/config/keys` |

## 2) API keys

```bash
cp code/pipeline/config/keys/pipeline/dsh/deepseek-flash.env.example \
   code/pipeline/config/keys/pipeline/dsh/deepseek-flash.env
# edit: DEEPSEEK_API_KEY=...
# same pattern for pipeline/claude/ and pipeline/codex/
```

| Harness | Typical model | Env var |
| --- | --- | --- |
| `dsh` | `deepseek-flash` | `DEEPSEEK_API_KEY` |
| `claude` | `claude-opus-5-5` | `OPENROUTER_API_KEY` / `ANTHROPIC_AUTH_TOKEN` (or direct `ANTHROPIC_API_KEY`) |
| `codex` | `openai/gpt-6.1-sol` | `OPENROUTER_API_KEY` |

Layout: `config/keys/pipeline/<harness>/<model_slug>.env`  
Shipped: one `*.env.example` per harness (`dsh` / `claude` / `codex`).  
**Never commit filled `.env` files** (gitignored).

Install the matching CLI (`dsh` / Claude Code / Codex) and ensure it is on `PATH` when the harness runs.

## 3) Data

| Need | Source |
| --- | --- |
| Smoke prepare packs | Run observe yourself, or use a local `dataset/prepare_data/` (not shipped; multi-GB) |
| MAVEBench annotations | HF [`yfChang/MAVE`](https://huggingface.co/datasets/yfChang/MAVE) → `benchmark/mavebench/` |
| Film clips (eval `--viz`) | gated HF [`yfChang/MAVE-film`](https://huggingface.co/datasets/yfChang/MAVE-film) → `benchmark/film/` |

## 4) Run — Metric Observation

Video → `data_ready.json` + `agent/` pack:

```bash
source code/pipeline/env.sh
$WB_PYTHON code/pipeline/observe/run.py \
  --list videos.txt \
  --out /path/to/prepare_root \
  --gpus 0,1,2,3
```

Requires perception weights from `env.sh`. For agent-only smoke, skip this and use `dataset/prepare_data/`.

## 5) Run — Agentic modeling (full MAVE)

```bash
source code/pipeline/env.sh
$WB_PYTHON code/pipeline/run_one.py \
  --case WV3K_0001 \
  --harness dsh \
  --gpu 0 \
  --data-root dataset/prepare_data \
  --out-root outputs/mave_dev
```

Batch:

```bash
$WB_PYTHON code/pipeline/run_batch.py \
  --harness dsh \
  --gpus 0,1,2,3 \
  --data-root dataset/prepare_data \
  --out-root outputs/mave_dev \
  --only WV3K_0001,WV3K_0002
```

Other harnesses: `--harness codex` (OpenRouter) or `--harness claude` (OpenRouter / Anthropic).

Per-case outputs: `scene.blend`, `whitemodel.mp4`, `run.json`, `agent/`.

Agent stop signal: write `log.md` and exit; harness post-renders `scene.blend` → `whitemodel.mp4`.

## 6) Run — pure prompt (`just_agent`)

Isolated baseline: agent sees **only** `video.mp4` + filled prompt (no `step.py` / observation toolkit).  
Reuses `code/pipeline/shared` + `harness/` + `paths.yaml`.

Requires a videos index JSON (`[{"code":"R237","path":"/abs/video.mp4"}, …]`):

```bash
source code/pipeline/env.sh
# fill paths.yaml videos_json=…  OR pass --videos-json
# keys: config/keys/pure/<harness>/… (missing → _test/ smoke fallback)
$WB_PYTHON code/just_agent/run_one.py \
  --case R237 \
  --harness dsh \
  --gpu 0 \
  --videos-json /path/to/videos.json
```

Prompts: `code/just_agent/prompts/whitemodel.txt` (EN) / `whitemodel_zh.txt` (ZH).  
Post-render: `code/just_agent/tools/render_blend_whitemodel.py` (`BLENDER` / `FFMPEG` / `WB_PYTHON`).

## 7) Run — eval

Method layout: `<method_root>/<shot_id>/scene.blend`

```bash
# smoke on shipped examples
python code/eval/evaluate.py \
  --method pure=code/eval/examples/pure_gpt-6.1-sol \
  --method mave=code/eval/examples/mave_gpt-6.1-sol \
  --clips F002 \
  --out outputs/eval_examples \
  --no-baseline

# full MAVEBench (needs benchmark/mavebench)
bash code/eval/run.sh --method mine=/path/to/outputs
```

## Agent checklist (do this in order)

1. Confirm GPU / Blender / Python import smoke tests pass.
2. Copy and fill `env.sh` + `paths.yaml` (never commit).
3. Copy and fill one harness `*.env` (never commit).
4. Prefer smoke on `dataset/prepare_data` + `run_one.py` before full observe.
5. Then eval a single shot; then scale batch / observe.
6. Do not paste secrets or machine home paths into prompts, README, or tracked code.

## What must not ship

| Item | Why |
| --- | --- |
| `code/pipeline/env.sh` | Machine-local |
| `code/pipeline/shared/paths.yaml` | Machine-local |
| `code/pipeline/config/keys/**/*.env` | API secrets |
| Hardcoded `/home/…/changyifan/…` in source | Leak author layout |

Tracked templates only: `*.example`, `paths.yaml.example`, `env.sh.example`.
